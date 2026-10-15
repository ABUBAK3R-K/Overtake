// The one glossary. Every plain-English explanation of a racing or modelling
// term in the UI comes from here, so the wording never drifts between views.

export const GLOSSARY = {
  box: "Come into the pit lane this lap to change tyres. Engineers say “box” on the radio.",
  stint: "The run of laps a driver does on one set of tyres, between pit stops.",
  compound:
    "The type of tyre. Softs are fastest but wear quickly; hards last longest but are slower. Intermediates and wets are for rain.",
  degradation: "How much slower a tyre gets each lap as it wears.",
  gap: "How far behind the leader a car is, in seconds.",
  interval: "How far behind the car directly ahead a car is, in seconds.",
  delta: "The difference between two times. Negative means quicker.",
  undercut:
    "Pitting before the car ahead so your fresh tyres gain enough time to come out in front when they stop.",
  overcut: "Staying out longer than the car ahead, hoping your lap times on old tyres beat their out-lap.",
  safetyCar:
    "A car that leads the field at reduced speed after an incident. Gaps shrink, and a pit stop costs about half as much time.",
  vsc: "Virtual safety car: every driver must slow to a set speed, without a physical car on track.",
  pitLoss:
    "The time a stop costs compared with driving past the pits. The simulator uses 22 seconds at every circuit, and 12.5 under a safety car.",
  monteCarlo: "Running the rest of the race many times with random variation, then counting how often each result happens.",
  regret: "How many places worse a choice turned out than the best choice available at the time.",
  fastestLap: "The quickest single lap anyone has set so far. Shown in purple, as on official timing screens.",
} as const;

export type GlossaryTerm = keyof typeof GLOSSARY;
