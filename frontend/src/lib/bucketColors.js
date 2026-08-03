// The bucket colours, in ONE place.
//
// They were duplicated: the job screen had its own COLORS map, the review screen hard-coded
// green/blue/red in CSS, and the catalog writer had a third table. The photographer picked
// Yellow for Extra and the app showed Blue and wrote Blue — three copies, none agreeing.
// The backend's CULL_MARKS defaults are pinned to DEFAULT_LABELS by a test.

export const COLORS = {
  Green: "#4caf78",
  Yellow: "#e6b84a",
  Red: "#d0655a",
  Blue: "#5a8fd6",
  Purple: "#9b6ad6",
  None: "#666",
};

export const LABEL_NAMES = ["Green", "Yellow", "Red", "Blue", "Purple", "None"];

export const DEFAULT_LABELS = { Selected: "Green", Extra: "Yellow", Rejected: "Red" };

// CSS custom properties for one bucket set. Every bucket-tinted style in the review screen
// (deck bars, grid badges, frame borders) already reads these three variables, so setting
// them on a wrapper re-tints the whole screen — no per-element plumbing.
export function bucketVars(labels) {
  const l = { ...DEFAULT_LABELS, ...(labels || {}) };
  return {
    "--selected": COLORS[l.Selected] || COLORS.Green,
    "--extra": COLORS[l.Extra] || COLORS.Yellow,
    "--rejected": COLORS[l.Rejected] || COLORS.Red,
  };
}
