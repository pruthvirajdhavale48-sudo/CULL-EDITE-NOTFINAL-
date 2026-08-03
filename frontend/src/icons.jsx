import React from "react";

const S = (p) => ({ width: 18, height: 18, viewBox: "0 0 24 24", fill: "none",
  stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round", strokeLinejoin: "round", ...p });

export const IconChip = (p) => (<svg {...S(p)}><rect x="6" y="6" width="12" height="12" rx="2" /><path d="M9 2v2M15 2v2M9 20v2M15 20v2M2 9h2M2 15h2M20 9h2M20 15h2" /></svg>);
export const IconBell = (p) => (<svg {...S(p)}><path d="M18 8a6 6 0 1 0-12 0c0 7-3 9-3 9h18s-3-2-3-9" /><path d="M13.7 21a2 2 0 0 1-3.4 0" /></svg>);
export const IconFolder = (p) => (<svg {...S(p)}><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" /></svg>);
export const IconCatalog = (p) => (<svg {...S(p)}><ellipse cx="12" cy="5" rx="8" ry="3" /><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5" /><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3" /></svg>);
export const IconEyeCheck = (p) => (<svg {...S(p)}><path d="M2 12s3.5-7 10-7c2 0 3.7.6 5 1.5" /><path d="M22 12s-3.5 7-10 7c-1.2 0-2.3-.2-3.3-.6" /><circle cx="12" cy="12" r="2.5" /><path d="M15 15l1.5 1.5L20 13" /></svg>);
export const IconSliders = (p) => (<svg {...S(p)}><path d="M4 6h10M18 6h2M4 12h2M10 12h10M4 18h8M16 18h4" /><circle cx="16" cy="6" r="2" /><circle cx="8" cy="12" r="2" /><circle cx="14" cy="18" r="2" /></svg>);
export const IconClock = (p) => (<svg {...S(p)}><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></svg>);
export const IconClose = (p) => (<svg {...S(p)}><path d="M6 6l12 12M18 6L6 18" /></svg>);
export const IconChevron = (p) => (<svg {...S(p)}><path d="M6 9l6 6 6-6" /></svg>);
export const IconArrowLeft = (p) => (<svg {...S(p)}><path d="M19 12H5M12 19l-7-7 7-7" /></svg>);
export const IconTrash = (p) => (<svg {...S(p)}><path d="M3 6h18M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2M6 6l1 14a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-14" /></svg>);
export const IconStar = (p) => (<svg {...S(p)}><path d="M12 3l2.9 5.9 6.5.9-4.7 4.6 1.1 6.5L12 18l-5.8 3 1.1-6.5L2.6 9.8l6.5-.9z" /></svg>);
export const IconStore = (p) => (<svg {...S(p)}><path d="M3 9l1.5-5h15L21 9M4 9v10a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1V9M4 9h16" /></svg>);
export const IconUser = (p) => (<svg {...S(p)}><circle cx="12" cy="8" r="4" /><path d="M4 21c0-4 4-6 8-6s8 2 8 6" /></svg>);
export const IconImage = (p) => (<svg {...S(p)}><rect x="3" y="4" width="18" height="16" rx="2" /><circle cx="8.5" cy="9.5" r="1.5" /><path d="M21 16l-5-5L5 20" /></svg>);
export const IconUpload = (p) => (<svg {...S(p)}><path d="M12 15V3M8 7l4-4 4 4M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4" /></svg>);
export const IconPlus = (p) => (<svg {...S(p)}><path d="M12 5v14M5 12h14" /></svg>);

export function LogoCE() {
  // CE monogram box matching the brand logo: gold C, white E, gold divider.
  return (
    <svg width="38" height="34" viewBox="0 0 62 62" xmlns="http://www.w3.org/2000/svg" aria-label="CullAndEdit">
      <rect x="1.1" y="1.1" width="59.8" height="59.8" rx="14" fill="#161618" stroke="#E6A817" strokeWidth="2.2" />
      <text x="10" y="42" fontFamily="Arial, sans-serif" fontSize="28" fontWeight="700" fill="#E6A817">C</text>
      <line x1="37" y1="4" x2="29" y2="58" stroke="#E6A817" strokeWidth="1.8" strokeLinecap="round" opacity="0.45" />
      <text x="37" y="42" fontFamily="Arial, sans-serif" fontSize="28" fontWeight="700" fill="#FFFFFF">E</text>
    </svg>
  );
}
