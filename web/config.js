// Site configuration. This is the only file you normally edit.
// Everything here is public by design (it ships to every browser).
export const CONFIG = {
  // Where the pipeline's published data lives. "data/" = same origin (GitHub Pages
  // artifact or Firebase Hosting rewrite). Use an absolute URL when the app shell
  // and the data are on different hosts, e.g. "https://nagohusa.github.io/ONS_SOHOHUNTER/data/".
  dataBase: "data/",

  // Refresh cadence for status/index. The pipeline runs every 20 minutes; polling
  // faster than a few minutes only burns bandwidth. Polling stops while the tab is hidden.
  refreshMinutes: 10,

  repo: "NAGOHUSA/ONS_SOHOHUNTER",

  // Firebase web config (Project settings -> Your apps -> Web app). Leave apiKey empty
  // to run fully static: review state is then kept in this browser only.
  firebase: {
    apiKey: "",
    authDomain: "",
    projectId: "",
    appId: "",
  },

  // Optional CORS proxy (firebase/functions frameProxy) for pixel-level work on
  // archival NASA frames. Empty = archival frames are shown but not pixel-readable.
  frameProxy: "",

  links: {
    sungrazerReport: "https://sungrazer.nrl.navy.mil/report",
    sungrazerReports: "https://sungrazer.nrl.navy.mil/reports",
    sungrazerContributor: "https://sungrazer.nrl.navy.mil/contributors/request_form",
    support: "https://buymeacoffee.com/ournightsky",
  },
};
