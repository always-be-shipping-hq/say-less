// Review state belongs to one Screens view. Never infer a name from pixels,
// file names or OCR; folder names are previews, not filesystem destinations.
function createScreenReview() {
  const folders = new Map();
  return {
    confirm(paths, label) {
      const name = String(label ?? "").trim().normalize("NFC");
      if (!name || !paths.length) return false;
      if (!/^[\p{L}\p{N}][\p{L}\p{M}\p{N} '\u2019-]{0,63}$/u.test(name))
        throw new Error("Enter a short name, not a path.");
      for (const path of paths) folders.set(path, "People/" + name);
      return true;
    },
    skip(paths) {
      for (const path of paths) folders.delete(path);
    },
    folder(path) { return folders.get(path) || ""; },
  };
}
