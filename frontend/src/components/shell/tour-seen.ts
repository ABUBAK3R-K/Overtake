export const KEY = "overtake-tour-done";

export function tourSeen() {
  try {
    return localStorage.getItem(KEY) === "1";
  } catch {
    return true; // storage blocked: do not nag on every visit
  }
}


export function markTourSeen() {
  try {
    localStorage.setItem(KEY, "1");
  } catch {
    /* storage blocked: the offer simply returns next visit */
  }
}
