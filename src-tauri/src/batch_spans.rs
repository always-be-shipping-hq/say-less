//! How a long recording is cut before a batch speech model sees it.
//!
//! Most of these models are trained on about 30 seconds. A successful call on
//! a longer buffer can still be only the start of the take, so audio past the
//! safe window is split before the first call. An error inside that window
//! is returned as-is.

/// 30s at 16 kHz. The window these batch models are trained to hear.
pub const BATCH_MAX_SAMPLES: usize = 30 * 16_000;

/// Moonshine rejects inputs shorter than 100 ms at 16 kHz.
const BATCH_MIN_SAMPLES: usize = 1_600;

/// Ignore gaps shorter than 300ms so a cut does not land inside a word.
pub const BATCH_MIN_SILENCE_SAMPLES: usize = 4_800;

/// Cut `[0, len)` into spans no longer than `max_samples`.
///
/// A span ends at the end of the latest long-enough silence that still fits,
/// so the cut falls between words. A speech region with no such silence is
/// hard-split at the cap, or earlier to leave a decodable final span.
/// Every sample belongs to exactly one span.
pub fn plan_batch_spans(len: usize, voiced: &[bool], max_samples: usize) -> Vec<(usize, usize)> {
    if len == 0 || max_samples == 0 {
        return Vec::new();
    }
    let min_tail = BATCH_MIN_SAMPLES.min(max_samples.div_ceil(2));
    let mut spans = Vec::new();
    let mut start = 0;
    while start < len {
        let remaining = len - start;
        if remaining <= max_samples {
            spans.push((start, len));
            break;
        }
        let window_end = (start + max_samples).min(len - min_tail);
        let cut = latest_silence_cut(voiced, start, window_end, len).unwrap_or(window_end);
        let cut = if cut <= start { window_end } else { cut };
        spans.push((start, cut));
        start = cut;
    }
    spans
}

/// Latest sample index where a silence of at least `BATCH_MIN_SILENCE_SAMPLES`
/// can end without passing `window_end`. `None` when the window has no such gap.
fn latest_silence_cut(
    voiced: &[bool],
    start: usize,
    window_end: usize,
    len: usize,
) -> Option<usize> {
    if voiced.len() != len || window_end <= start {
        return None;
    }
    let mut index = start;
    let mut best: Option<usize> = None;
    while index < window_end {
        let voiced_here = voiced.get(index).copied().unwrap_or(true);
        if voiced_here {
            index += 1;
            continue;
        }
        let run_start = index;
        // At the window edge only look far enough to qualify the gap.
        let lookahead = window_end
            .max(run_start.saturating_add(BATCH_MIN_SILENCE_SAMPLES))
            .min(len);
        while index < lookahead && !voiced[index] {
            index += 1;
        }
        let run_end = index;
        if run_end - run_start < BATCH_MIN_SILENCE_SAMPLES {
            continue;
        }
        let cut = run_end.min(window_end);
        if cut > start {
            best = Some(cut);
        }
    }
    best
}

// Script extensions include shared punctuation such as the ideographic full stop.
// Hangul is deliberately not included: Korean normally separates words.
fn unspaced_script(c: char) -> bool {
    static UNSPACED: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"[\p{scx:Han}\p{scx:Hiragana}\p{scx:Katakana}\p{scx:Bopomofo}\p{scx:Thai}\p{scx:Lao}\p{scx:Khmer}\p{scx:Myanmar}]")
            .expect("valid Unicode script classes")
    });
    UNSPACED.is_match(c.encode_utf8(&mut [0; 4]))
}

/// Preserve explicit word breaks; infer a separator only where the scripts need one.
pub fn join_span_texts(parts: &[String]) -> String {
    let mut text = String::new();
    let mut trailing_space = false;
    for raw in parts {
        let part = raw.trim();
        if part.is_empty() {
            continue;
        }
        if let (Some(last), Some(first)) = (text.chars().next_back(), part.chars().next()) {
            if trailing_space
                || raw.starts_with(char::is_whitespace)
                || !(unspaced_script(last) && unspaced_script(first))
            {
                text.push(' ');
            }
        }
        text.push_str(part);
        trailing_space = raw.ends_with(char::is_whitespace);
    }
    text
}

/// Split before the first call when the buffer is longer than `max_samples`.
/// A model that returns text for that whole buffer is not trusted: the text
/// can be only the start of the take. Audio inside the window is one call,
/// and an error there is returned without building a mask.
pub fn transcribe_falling_back_to_spans<E, F, M>(
    len: usize,
    max_samples: usize,
    mut transcribe_range: F,
    voiced_mask: M,
) -> Result<String, E>
where
    F: FnMut(usize, usize) -> Result<String, E>,
    M: FnOnce() -> Vec<bool>,
{
    if max_samples > 0 && len > max_samples {
        let voiced = voiced_mask();
        let mut parts = Vec::new();
        for (start, end) in plan_batch_spans(len, &voiced, max_samples) {
            parts.push(transcribe_range(start, end)?);
        }
        return Ok(join_span_texts(&parts));
    }
    transcribe_range(0, len)
}

/// Conflicting detections must not be guessed again from the joined text.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SpanLanguage<'a> {
    Unknown,
    Detected(&'a str),
    Conflicting,
}

pub(crate) fn span_language<'a>(spans: impl Iterator<Item = Option<&'a str>>) -> SpanLanguage<'a> {
    let mut evidence = spans.flatten().filter(|s| !s.is_empty() && *s != "auto");
    match evidence.next() {
        None => SpanLanguage::Unknown,
        Some(first) if evidence.all(|next| next == first) => SpanLanguage::Detected(first),
        Some(_) => SpanLanguage::Conflicting,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(len: usize, speech: &[(usize, usize)]) -> Vec<bool> {
        let mut voiced = vec![false; len];
        for &(start, end) in speech {
            for sample in voiced.iter_mut().take(end).skip(start) {
                *sample = true;
            }
        }
        voiced
    }

    fn hard_splits(len: usize, max_samples: usize) -> Vec<(usize, usize)> {
        let mut spans = Vec::new();
        let mut start = 0;
        while start < len {
            let end = (start + max_samples).min(len);
            if end == start {
                break;
            }
            spans.push((start, end));
            start = end;
        }
        spans
    }

    #[test]
    fn language_conflict_survives_later_matching_or_unidentified_spans() {
        for spans in [
            vec![Some("pt"), Some("en")],
            vec![Some("en"), Some("pt")],
            vec![Some("pt"), Some("en"), Some("pt"), None],
        ] {
            assert_eq!(span_language(spans.into_iter()), SpanLanguage::Conflicting);
        }
        assert_eq!(
            span_language([Some("pt"), None, Some("pt")].into_iter()),
            SpanLanguage::Detected("pt")
        );
        assert_eq!(
            span_language([None, Some("auto"), Some("")].into_iter()),
            SpanLanguage::Unknown
        );
    }

    #[test]
    fn long_input_is_split_and_all_text_comes_back() {
        let rate = 16_000;
        let len = 120 * rate;
        let speech = [(0, 40 * rate), (41 * rate, 81 * rate), (82 * rate, len)];
        let voiced = mask(len, &speech);
        let spans = plan_batch_spans(len, &voiced, BATCH_MAX_SAMPLES);

        assert!(
            spans.len() >= 3,
            "a 2-minute dictation must be split, got {} span(s)",
            spans.len()
        );
        assert_eq!(spans.first().map(|span| span.0), Some(0));
        assert_eq!(spans.last().map(|span| span.1), Some(len));
        for window in spans.windows(2) {
            assert_eq!(window[0].1, window[1].0, "spans must cover the audio once");
        }
        for &(start, end) in &spans {
            assert!(end > start);
            assert!(end - start <= BATCH_MAX_SAMPLES);
        }

        let parts: Vec<String> = spans
            .iter()
            .enumerate()
            .map(|(index, _)| format!("piece{index}"))
            .collect();
        let text = join_span_texts(&parts);
        for index in 0..spans.len() {
            let word = format!("piece{index}");
            assert!(
                text.split_whitespace().any(|token| token == word),
                "missing {word} in joined text",
                word = word
            );
        }
    }

    #[test]
    fn split_output_respects_script_boundaries() {
        for (left, right, expected) in [
            ("東京", "都です", "東京都です"),
            ("あの", "カメラ", "あのカメラ"),
            ("你好。", "世界", "你好。世界"),
            ("ภาษา", "ไทย", "ภาษาไทย"),
            ("ภาษา ", "ไทย", "ภาษา ไทย"),
        ] {
            assert_eq!(decode_pair(left, right), expected);
        }
    }

    #[test]
    fn split_output_separates_space_delimited_words_once() {
        for (left, right, expected) in [
            ("hello", "world", "hello world"),
            (" hello  ", "  world ", "hello world"),
            ("안녕", "세계", "안녕 세계"),
        ] {
            assert_eq!(decode_pair(left, right), expected);
        }
    }

    fn decode_pair(left: &str, right: &str) -> String {
        transcribe_falling_back_to_spans(
            2,
            1,
            |start, _| Ok::<_, ()>(if start == 0 { left } else { right }.into()),
            Vec::new,
        )
        .unwrap()
    }

    #[test]
    fn a_speech_region_longer_than_the_cap_is_hard_split() {
        let len = 70 * 16_000;
        let voiced = vec![true; len];
        let spans = plan_batch_spans(len, &voiced, BATCH_MAX_SAMPLES);
        let expected = hard_splits(len, BATCH_MAX_SAMPLES);
        assert_eq!(spans, expected);
        assert_eq!(spans.len(), 3, "70s of speech at a 30s cap is three spans");
    }

    #[test]
    fn thirty_seconds_plus_a_short_tail_returns_the_full_transcript() {
        let len = BATCH_MAX_SAMPLES + 800; // 30.05 s at 16 kHz
        for voiced in [Vec::new(), vec![true; len], vec![false; len]] {
            let mut consumed = 0;
            let text = transcribe_falling_back_to_spans(
                len,
                BATCH_MAX_SAMPLES,
                |start, end| {
                    if !(1_600..=BATCH_MAX_SAMPLES).contains(&(end - start)) {
                        return Err("outside decoder window");
                    }
                    assert_eq!(start, consumed);
                    consumed = end;
                    Ok(if end == len { "ending" } else { "beginning" }.into())
                },
                || voiced,
            );
            assert_eq!(text.as_deref(), Ok("beginning ending"));
            assert_eq!(consumed, len);
        }
    }

    #[test]
    fn a_failed_long_buffer_comes_back_from_the_pieces() {
        let rate = 16_000;
        let len = 120 * rate;
        let voiced = mask(
            len,
            &[(0, 40 * rate), (41 * rate, 81 * rate), (82 * rate, len)],
        );
        let mut calls = Vec::new();
        let text = transcribe_falling_back_to_spans(
            len,
            BATCH_MAX_SAMPLES,
            |start, end| {
                calls.push(end - start);
                Ok::<_, &str>(format!("piece-{start}"))
            },
            || voiced.clone(),
        )
        .expect("chunks must cover the dictation");
        assert!(
            calls.len() >= 3,
            "a long take is split before the first call, got {}",
            calls.len()
        );
        assert!(
            calls.iter().all(|samples| *samples <= BATCH_MAX_SAMPLES),
            "every call must stay inside the safe window"
        );
        assert!(
            text.split_whitespace()
                .any(|token| token.starts_with("piece-")),
            "the joined pieces must be the result"
        );
    }

    #[test]
    fn a_truncated_success_on_a_long_take_is_not_shipped() {
        let rate = 16_000;
        let len = 90 * rate;
        let voiced = vec![true; len];
        let mut calls = Vec::new();
        let text = transcribe_falling_back_to_spans(
            len,
            BATCH_MAX_SAMPLES,
            |start, end| {
                calls.push(end - start);
                if end - start > BATCH_MAX_SAMPLES {
                    Ok::<_, &str>("only-the-start".to_string())
                } else {
                    Ok(format!("piece-{start}"))
                }
            },
            || voiced.clone(),
        )
        .expect("pieces cover the take");
        assert_ne!(
            text, "only-the-start",
            "a model that returns only the start of a long take must not ship that prefix"
        );
        assert!(
            calls.iter().all(|samples| *samples <= BATCH_MAX_SAMPLES),
            "every call must stay inside the safe window"
        );
        assert!(
            text.split_whitespace()
                .any(|token| token.starts_with("piece-")),
            "the joined pieces must be the result"
        );
    }

    #[test]
    fn audio_inside_the_window_stays_one_call() {
        let mut calls = 0;
        let text = transcribe_falling_back_to_spans(
            BATCH_MAX_SAMPLES,
            BATCH_MAX_SAMPLES,
            |_, _| {
                calls += 1;
                Ok::<_, &str>("whole".to_string())
            },
            || panic!("mask must not be built when the audio is inside the window"),
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(text, "whole");
    }

    #[test]
    fn an_error_inside_the_window_is_returned() {
        let err = transcribe_falling_back_to_spans(
            BATCH_MAX_SAMPLES,
            BATCH_MAX_SAMPLES,
            |_, _| Err::<String, &str>("nope"),
            || panic!("mask must not be built when the audio is inside the window"),
        );
        assert_eq!(err, Err("nope"));
    }

    #[test]
    fn a_failed_piece_is_not_dropped() {
        let len = 90 * 16_000;
        let voiced = vec![true; len];
        let mut seen = 0;
        let err = transcribe_falling_back_to_spans(
            len,
            BATCH_MAX_SAMPLES,
            |start, end| {
                assert!(end - start <= BATCH_MAX_SAMPLES);
                seen += 1;
                if seen == 1 {
                    Ok::<_, &str>("first".to_string())
                } else {
                    Err("piece failed")
                }
            },
            || voiced.clone(),
        );
        assert_eq!(err, Err("piece failed"));
    }
    #[test]
    fn retry_after_a_failed_span_covers_the_original_take() {
        let samples = vec![0.0_f32; BATCH_MAX_SAMPLES + 320];
        let mut failed_ranges = vec![];
        let failed = transcribe_falling_back_to_spans(
            samples.len(),
            BATCH_MAX_SAMPLES,
            |start, end| {
                failed_ranges.push((start, end));
                if start == 0 {
                    Ok("fixture".into())
                } else {
                    Err("decoder unavailable")
                }
            },
            Vec::new,
        );
        assert_eq!(failed, Err("decoder unavailable"));
        let split = samples.len() - BATCH_MIN_SAMPLES;
        assert_eq!(failed_ranges, [(0, split), (split, samples.len())]);
        let mut retried = 0;
        let result = transcribe_falling_back_to_spans(
            samples.len(),
            BATCH_MAX_SAMPLES,
            |start, end| {
                retried += samples[start..end].len();
                Ok::<_, ()>("fixture".into())
            },
            Vec::new,
        );
        assert_eq!(retried, samples.len());
        assert_eq!(result.unwrap(), "fixture fixture");
    }
}
