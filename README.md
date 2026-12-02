# ProsopixAI (web)

Find one person across a large photo archive. Everything runs *in your browser*: the face model is loaded
from this repo, photos are read locally, and nothing is uploaded anywhere.

*Live demo:* https://dakshsawant.github.io/ProsopixAI-web/

## How it works
1. *Reference photos:* choose 1-5 clear photos of the person.
2. *Photo archive:* choose a folder. Subfolders are included.
3. *Build index / Find person:* every face is embedded once. The index is cached on your device (IndexedDB),
   so a re-run scans only new or changed photos.
4. Adjust *strictness, filter Solo / Group, then **Export*. Chrome and Edge copy into Solo/ and Group/
   folders you pick. Other browsers download a zip. Either way you get a search_report.csv.
   Originals are never touched.

Use a recent Chrome or Edge for the best speed (WebGPU). Firefox and Safari fall back to CPU (WASM).

## Publish on GitHub Pages
1. Create a repository and push the contents of this folder to the main branch.
2. Go to repo *Settings → Pages → Build and deployment. Set Source to *Deploy from a branch,
   Branch to main, and folder to / (root).
3. Wait a minute, then open the URL shown on that page.

To test locally, run python -m http.server in this folder and open http://localhost:8000.

## What is inside
| Path | Purpose |
|---|---|
| index.html, style.css, js/ | The app (js/engine.js is the face pipeline, js/app.js the interface) |
| models/ | InsightFace buffalo_sc (SCRFD det_500m + MobileFaceNet w600k_mbf), about 16 MB |
| vendor/ | ONNX Runtime Web 1.20.1 and JSZip 3.10.1, self-hosted so the page needs no CDN |

## Notes
- The browser build uses the compact buffalo_sc model so it fits GitHub's 100 MB file limit and loads quickly.
  The desktop app's larger buffalo_l recognition model is more accurate on hard cases (profiles, small faces).
- Browsers cannot decode TIFF, HEIC or RAW, so those files are skipped.
- Indexing speed depends on your device. Expect roughly 1-3 photos/s on CPU and several times that with WebGPU.
- Face matching produces candidates, not proof of identity. Only search photos you have the right to use.

## Licenses
Code: your choice (add a LICENSE file). The InsightFace models are released for *non-commercial research use only*;
check their terms before using this commercially. ONNX Runtime Web is MIT. JSZip is MIT or GPLv3.

## Screenshot
<img width="1200" height="760" alt="prosopixai-web" src="https://github.com/user-attachments/assets/5291f04f-9ea1-41c8-99d2-3ccfb094b21f" />
