// Free members on the Comets page: beside the live pictures, what the supporter tools would add to this very picture. Real counts, no positions.
import { LEVEL, dataUrl } from "./data.js";
import { get } from "./demo.js";
const box = document.getElementById("teaser");
if (box && LEVEL === "free") {
  const [st, reps] = await Promise.all([get(dataUrl("status.json")).catch(() => null), get("submitted/reports.json").catch(() => null)]), r = reps?.reports.find((x) => x.sigma >= 13) || reps?.reports[0];
  const show = () => {
    const cam = document.querySelector('#instSeg [aria-selected="true"]')?.dataset.inst || "C3", v = st?.instruments?.[cam] || {}, name = cam.replace("CCOR", "CCOR-"), known = v.known_or_reported || 0;
    box.innerHTML = `<div class="card tease"><span class="who-can paid">Supporter</span><h2>What the search sees in ${name}</h2>
        <div class="tease-n"><div><b>${v.candidates ?? "–"}</b>moving tracks scored</div><div><b>${known}</b>known or reported</div><div><b>${v.top_score != null ? Math.round(v.top_score) : "–"}</b>best score of 100</div></div>
        <p>${known ? `${known === 1 ? "One object in this picture has" : `${known} objects in this picture have`} a name. Supporters see ${known === 1 ? "it" : "them"} circled, with ${known === 1 ? "its" : "their"} path.` : "Supporters see each track drawn on the picture, with its score."}</p>
        ${r ? `<div class="tease-c"><img src="${r.image}" alt="Added pictures of a reported comet: a bright dot in the middle" width="92" height="92" loading="lazy"><div><small>Example of a result</small><b>Possible ${r.group || ""} comet</b><span>${r.sigma}σ · ${r.speed} px/h · ${r.frames} pictures</span></div></div>` : ""}
        <div class="actions"><a class="btn" href="account#plans">Become a supporter</a><a class="btn ghost" href="detections#try">Find a comet yourself</a></div></div>
      <div class="card"><h3>What you can do here</h3><ul class="plain"><li>Switch between four cameras</li><li>Play the newest pictures, or go back and forth</li><li>Press <b>Glow removed</b> or <b>Difference</b> to make moving things stand out</li><li>Scroll or pinch to zoom, drag to move</li></ul></div>`;
  };
  show(); document.getElementById("instSeg").addEventListener("click", () => setTimeout(show));
  new MutationObserver(show).observe(document.getElementById("instSeg"), { subtree: true, attributeFilter: ["aria-selected"] });
}
