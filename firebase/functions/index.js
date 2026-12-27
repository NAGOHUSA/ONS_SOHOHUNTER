// Members area: Google sign-in and gated data (see members.js).
Object.assign(exports, require("./members"));

// Extras that are not in use (frame proxy, instant sweeps): set OPTIONAL_FUNCTIONS=1 in .env to deploy them too.
if (process.env.OPTIONAL_FUNCTIONS === "1") Object.assign(exports, require("./optional"));
