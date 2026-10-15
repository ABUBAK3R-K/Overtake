// "Start with a moment": real decision points, phrased as the question at
// that lap. Every fact was checked against the ingested data (pit_stops and
// race_control tables), and nothing after the lap is mentioned: the spoiler
// boundary holds on the landing page too.

export interface Moment {
  raceId: string;
  lap: number;
  totalLaps: number;
  driver: string;
  question: string;
}

export const MOMENTS: Moment[] = [
  {
    raceId: "2023_bahrain",
    lap: 13,
    totalLaps: 57,
    driver: "VER",
    question: "Leclerc has just stopped for hards. Does Verstappen answer now, or stay out?",
  },
  {
    raceId: "2023_australia",
    lap: 7,
    totalLaps: 58,
    driver: "HAM",
    question: "The safety car is out. Russell and Sainz dive in for hards. Does Hamilton follow?",
  },
  {
    raceId: "2023_monaco",
    lap: 51,
    totalLaps: 78,
    driver: "VER",
    question: "Rain arrives. Bottas and Stroll switch to intermediates; the leaders are still on slicks.",
  },
  {
    raceId: "2022_italy",
    lap: 48,
    totalLaps: 53,
    driver: "LEC",
    question: "A safety car with five laps left. Verstappen and Leclerc both box for softs. Was it worth it?",
  },
];

export const HERO = MOMENTS[0];
