/*
 * SAM vs MedSAM - defence deck.
 * 17 presented slides, then an appendix that is not presented but answers
 * the questions a jury actually asks. Fifteen of the seventeen are the
 * five conditions and their framing; two are the brief's stretch goals,
 * the trained decoder and the demo.
 *
 * Build:  NODE_PATH=<dir with pptxgenjs> node scripts/build_deck.js
 * Writes SAM_vs_MedSAM_defence_15min.pptx at the repository root.
 *
 * Theme "Ink & Copper". Blue is SAM and amber is MedSAM everywhere, in
 * charts and in figures; copper is a typographic accent and never a data
 * colour. Green is always the expert's outline.
 */
const path = require("path");
const pptxgen = require("pptxgenjs");
// pptxgenjs cannot write theme colours, so they are injected into the
// written file afterwards. The helper ships with the pptx skill; point
// APPLY_THEME_JS at it, or the deck still builds with Office's stock
// palette and says so.
let applyTheme = null;
try {
  ({ applyTheme } = require(process.env.APPLY_THEME_JS ||
    "C:/Users/oman/.claude/skills/synced/46eb5028-e47a-4f31-a0aa-027389e853de_04c62f06-5f8d-4932-ba36-c87c7fa1b85c/pptx/scripts/apply_theme.js"));
} catch (e) {
  console.warn("apply_theme.js not found - building without theme colours.\n" +
               "Set APPLY_THEME_JS to its path to get the real palette.");
}

// Figures live where the scripts that make them write them. auroc_bars.png
// and failure_thin.jpg come from Part 3 and are checked in alongside.
const ASSETS = path.join(__dirname, "..", "outputs", "figures");
const OUT = process.env.DECK_OUT ||
  path.join(__dirname, "..", "SAM_vs_MedSAM_defence_15min.pptx");

const T = {
  name: "Ink and Copper",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "111827", dk2: "1F2937", lt1: "FFFFFF", lt2: "F5F5F4",
    accent1: "2563EB", accent2: "D97706", accent3: "6B7280",
    accent4: "C2410C", accent5: "9CA3AF", accent6: "292524",
    hlink: "2563EB", folHlink: "6B7280",
  },
};
const C = T.colors;
const COPPER_LIGHT = "E07A4F";
const RULE = "E7E5E4";
const STONE = "78716C";

const MX = 0.62;
const CW = 13.333 - 2 * MX;
const BODY_Y = 1.52;
const FOOT_Y = 6.80;

const pres = new pptxgen();
pres.defineLayout({ name: "WIDE16X9", width: 13.333, height: 7.5 });
pres.layout = "WIDE16X9";
pres.theme = { headFontFace: T.headFontFace, bodyFontFace: T.bodyFontFace };
pres.author = "Project A - Role 2";
pres.title = "SAM and MedSAM for oral lesion annotation";

/* ---------------------------------------------------------------- layouts */
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.lt1 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: MX, y: 0.38, w: CW, h: 0.26,
        fontSize: 11, bold: true, charSpacing: 1.6, color: C.accent4,
        fontFace: T.bodyFontFace, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.66, w: CW, h: 0.72,
        fontSize: 29, color: C.dk1, fontFace: T.headFontFace, align: "left",
        valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "footnote", type: "body", x: MX, y: FOOT_Y, w: CW - 0.5, h: 0.46,
        fontSize: 10, color: C.accent3, fontFace: T.bodyFontFace, align: "left",
        valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.78, y: FOOT_Y, w: 0.4, h: 0.3, fontSize: 10, color: C.accent5,
    align: "right", fontFace: T.bodyFontFace },
});

pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.dk1 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: MX, y: 0.38, w: CW, h: 0.26,
        fontSize: 11, bold: true, charSpacing: 1.6, color: COPPER_LIGHT,
        fontFace: T.bodyFontFace, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.66, w: CW, h: 0.9,
        fontSize: 32, color: C.lt1, fontFace: T.headFontFace, align: "left",
        valign: "middle", margin: 0 }, text: "" } },
  ],
});

/* ---------------------------------------------------------------- helpers */
const txt = (s, o) => s.addText(o.text, Object.assign({ isTextBox: true, margin: 0,
  fontFace: T.bodyFontFace, color: C.dk2 }, o.opt));

function panel(s, x, y, w, h, fill) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.05,
    fill: { color: fill || C.lt2 }, line: { color: RULE, width: 0.75 },
    objectName: "panel" });
}

function statTile(s, x, y, w, h, value, label, valueSize) {
  panel(s, x, y, w, h);
  txt(s, { text: value, opt: { x: x + 0.22, y: y + 0.14, w: w - 0.44, h: 0.58,
    fontSize: valueSize || 32, color: C.accent4, fontFace: T.headFontFace,
    valign: "middle" } });
  txt(s, { text: label, opt: { x: x + 0.22, y: y + 0.74, w: w - 0.44, h: h - 0.88,
    fontSize: 12, color: C.dk2, lineSpacingMultiple: 1.12, valign: "top" } });
}

function rule(s, x, y, w, col) {
  s.addShape(pres.ShapeType.line, { x, y, w, h: 0,
    line: { color: col || RULE, width: 1 }, objectName: "rule" });
}

function newSlide(master, kicker, title, footnote) {
  const s = pres.addSlide({ masterName: master });
  if (kicker) s.addText(kicker, { placeholder: "kicker" });
  if (title) s.addText(title, { placeholder: "title" });
  if (footnote) s.addText(footnote, { placeholder: "footnote" });
  return s;
}

const axisOpts = {
  catAxisLabelColor: C.accent3, valAxisLabelColor: C.accent3,
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: RULE, size: 1 }, catGridLine: { style: "none" },
  catAxisLineShow: false, valAxisLineShow: false, dataLabelFontFace: "+mn-lt",
};

const tblHead = (t) => ({ text: t, options: { bold: true, color: "FFFFFF",
  fill: { color: C.dk2 }, fontSize: 11.5, fontFace: T.bodyFontFace,
  margin: [9, 10, 9, 10], valign: "middle" } });
const tblCell = (t, o) => ({ text: t, options: Object.assign({ fontSize: 12,
  color: C.dk2, fontFace: T.bodyFontFace, margin: [10, 10, 10, 10],
  valign: "middle" }, o || {}) });

/* ================================================================ SLIDE 1 */
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("PROJECT A   \u00b7   AIVANCITY PGE4   \u00b7   DECEMBER 2026", { placeholder: "kicker" });
  txt(s, { text: "Can SAM and MedSAM outline oral lesions\nwell enough to help experts?",
    opt: { x: MX, y: 1.75, w: CW - 1.2, h: 1.9, fontSize: 40, color: C.lt1,
      fontFace: T.headFontFace, lineSpacingMultiple: 1.08, valign: "top" } });
  txt(s, { text: "Promptable segmentation on smartphone photographs, with an expert in the loop",
    opt: { x: MX, y: 3.72, w: CW - 1.2, h: 0.4, fontSize: 17, color: "D1D5DB" } });
  [["PART 1", "Data and ground truth", "Speaker 1"],
   ["PART 2", "Models and prompts", "Speaker 2"],
   ["PART 3", "Uncertainty and validation", "Speaker 3"]].forEach(([k, v, who], i) => {
    const x = MX + i * 3.5;
    rule(s, x, 4.78, 3.1, "374151");
    txt(s, { text: k, opt: { x, y: 4.91, w: 3.1, h: 0.26, fontSize: 10.5, bold: true,
      charSpacing: 1.4, color: COPPER_LIGHT } });
    txt(s, { text: v, opt: { x, y: 5.19, w: 3.1, h: 0.58, fontSize: 14.5, color: "E5E7EB",
      lineSpacingMultiple: 1.1, valign: "top" } });
    txt(s, { text: who, opt: { x, y: 5.84, w: 3.1, h: 0.3, fontSize: 12, color: "9CA3AF" } });
  });
  txt(s, { text: "Peradeniya oral cavity dataset  \u00b7  3,349 lesions  \u00b7  622 patients",
    opt: { x: MX, y: 6.55, w: CW, h: 0.34, fontSize: 12, color: "9CA3AF" } });
  s.addNotes("Our question is whether two promptable segmentation models, SAM and MedSAM, can outline oral lesions on smartphone photographs well enough for an expert to rely on them.\nThree steps: data, models and prompts, uncertainty. Fifteen minutes, so I will keep the detail for the appendix and for questions.");
}

/* ================================================================ SLIDE 2 */
{
  const s = newSlide("CONTENT", "THE PROBLEM",
    "Somebody has to draw this outline, 3,349 times",
    "GLOBOCAN 2022 (IARC). American Cancer Society / SEER, tongue subsite, diagnosed 2015-2021. The annotation bottleneck is the premise of this project, not a result: we did not time real annotation.");
  s.addImage({ path: path.join(ASSETS, "deck_task.png"),
    x: MX, y: 1.42, w: CW, h: CW / 3.077,
    objectName: "one lesion outlined by the expert and by both models" });

  const y = 5.40;
  rule(s, MX, y - 0.12, CW);
  const facts = [
    ["389,846", "new cases of lip and oral cavity cancer worldwide in 2022"],
    ["1st", "most common cancer in men in Sri Lanka, where these photographs come from"],
    ["88% \u2192 39%", "five-year survival for tongue cancer, found early against found late"],
  ];
  const fw = (CW - 2 * 0.4) / 3;
  facts.forEach(([v, l], i) => {
    const x = MX + i * (fw + 0.4);
    txt(s, { text: v, opt: { x, y: y + 0.02, w: fw, h: 0.42, fontSize: 21,
      color: C.accent4, fontFace: T.headFontFace, valign: "middle" } });
    txt(s, { text: l, opt: { x, y: y + 0.48, w: fw, h: 0.62, fontSize: 11.5,
      color: C.accent3, lineSpacingMultiple: 1.12, valign: "top" } });
  });
  s.addNotes("This is the whole problem on one slide. On the left, a photograph with the lesion outlined by an expert in green. In the middle and on the right, the masks SAM and MedSAM produced from a box around that lesion. Both reach Dice 0.99 here. Dice is simply the overlap between the model's mask and the expert's, 0 to 1.\nNow the catch: somebody drew that green outline by hand, and our dataset has 3,349 of them. Expert time is what makes screening datasets expensive.\nThe numbers at the bottom say why it is worth the trouble: 390,000 new cases a year worldwide, the first cancer in men in Sri Lanka where these photographs come from, and survival falling from 88 to 39 per cent when the cancer is found late.\nTo be clear, we did not time real annotation. The bottleneck is our premise, not something we measured.");
}

/* ================================================================ SLIDE 3 */
{
  const s = newSlide("CONTENT", "THE PLAN",
    "Five conditions, and who answers each",
    "Dice: overlap between the model's mask and the expert's, 0 to 1; 0.8 or more counts as good, the level set in the project brief. Clicks: corrections a simulated expert needs. Doubt: how much the mask changes when the same box is redrawn.");
  panel(s, MX, BODY_Y, CW, 0.98, "FFFFFF");
  txt(s, { text: "If a model is going to draft outlines an expert signs off on, it has to clear five bars. We tested each one.",
    opt: { x: MX + 0.34, y: BODY_Y + 0.16, w: CW - 0.68, h: 0.66, fontSize: 18,
      color: C.dk1, italic: true, valign: "middle", lineSpacingMultiple: 1.1 } });

  const qs = [
    ["1", "The mask has to\nbe good enough", "Dice \u00b7 part 2"],
    ["2", "It has to survive a\nroughly drawn box", "Dice \u00b7 part 2"],
    ["3", "Fixing it has to be\ncheaper than drawing", "Clicks \u00b7 part 2"],
    ["4", "It has to flag its\nown bad masks", "Doubt \u00b7 part 3"],
    ["5", "It must not invent a\nlesion that is absent", "Confidence \u00b7 part 3"],
  ];
  const qw = (CW - 4 * 0.26) / 5;
  qs.forEach(([n, q, m], i) => {
    const x = MX + i * (qw + 0.26);
    panel(s, x, 2.92, qw, 2.42);
    txt(s, { text: n, opt: { x: x + 0.22, y: 3.06, w: 0.6, h: 0.54, fontSize: 30,
      color: C.accent4, fontFace: T.headFontFace, valign: "middle" } });
    txt(s, { text: q, opt: { x: x + 0.22, y: 3.68, w: qw - 0.44, h: 1.1, fontSize: 14,
      color: C.dk1, lineSpacingMultiple: 1.14, valign: "top" } });
    txt(s, { text: m.toUpperCase(), opt: { x: x + 0.22, y: 4.86, w: qw - 0.44, h: 0.3,
      fontSize: 10, bold: true, charSpacing: 1.2, color: STONE } });
  });
  panel(s, MX, 5.52, CW, 0.92, "FFFFFF");
  txt(s, { text: [
    { text: "Part 1 ", options: { bold: true, color: C.accent4 } },
    { text: "builds the ground truth and the metrics that all five conditions are measured with. Beyond the five, the brief\u2019s two stretch goals: training the decoder, and a working demo.", options: { color: C.dk1 } },
  ], opt: { x: MX + 0.34, y: 5.52, w: CW - 0.68, h: 0.92, fontSize: 15, valign: "middle" } });
  s.addNotes("Rather than ask an open question, we turned it into five conditions the tool has to satisfy. Each one becomes a verdict on the tool, not a score for a model.\nOne: the mask has to be good enough to be worth keeping. Two: it has to survive a box drawn roughly, because that is how a clinician draws. Three: correcting it has to be cheaper than drawing from scratch. Four: it has to tell us which of its masks are bad, otherwise the expert checks everything and we have saved nothing. Five: it must not invent a lesion where there is none.\nThree measures answer all five: Dice, clicks, and doubt. I will take the conditions in order.");
}

/* ================================================================ SLIDE 4 */
{
  const s = newSlide("CONTENT", "PART 1  \u00b7  SPEAKER 1  \u00b7  DATA AND GROUND TRUTH",
    "Every number in this project is measured against this mask",
    "Annotation(2).json, filtered to category_id 1, joined to Imagewise_Data.csv and Patientwise_Data.csv. The polygon format is flat rather than standard COCO, and the area field had to be recomputed. Same lesion as the problem slide.");
  s.addImage({ path: path.join(ASSETS, "deck_groundtruth.png"),
    x: MX, y: 1.42, w: CW, h: CW / 3.000,
    objectName: "photograph, expert polygon and the binary mask it becomes" });

  const y = 5.62;
  rule(s, MX, y - 0.12, CW);
  const facts = [
    ["3,358 \u2192 3,349", "lesion polygons read from the annotation file, then scored after quality control"],
    ["622", "patients, matched by longest common prefix, never by trimming the file name"],
    ["2.6%", "of the image is the median lesion; the one above, at 35%, is far larger than typical"],
  ];
  const fw = (CW - 2 * 0.4) / 3;
  facts.forEach(([v, l], i) => {
    const x = MX + i * (fw + 0.4);
    txt(s, { text: v, opt: { x, y: y + 0.02, w: fw, h: 0.4, fontSize: 20,
      color: C.accent4, fontFace: T.headFontFace, valign: "middle" } });
    txt(s, { text: l, opt: { x, y: y + 0.44, w: fw, h: 0.68, fontSize: 11.5,
      color: C.accent3, lineSpacingMultiple: 1.12, valign: "top" } });
  });
  s.addNotes("Part 1. Before any model runs, somebody has to turn an annotation file into something a model can be scored against.\nOn the left the photograph as the phone recorded it. In the middle the expert's polygon - 34 vertices in this case. On the right the binary mask: that is what every Dice, every IoU and every click in this presentation is measured against.\nThree things worth knowing. The annotation file holds 3,358 lesion polygons; 3,349 survive quality control. Patients are matched to photographs by longest common prefix, because stripping the last part of a file name silently merges different patients. And this lesion is unusually large - it covers 35% of the image where the median is 2.6%, so do not read it as typical.\n[Speaker 1: this slide is built from what the repository shows. Check the polygon count and the matching rule against your own code.]");
}

/* =============================================================== SLIDE 7 */
{
  const s = newSlide("CONTENT", "PART 1  \u00b7  SPEAKER 1  \u00b7  DATA AND GROUND TRUTH",
    "Three traps, and the metrics everything is scored with",
    "Peradeniya smartphone dataset: 3,000 photographs from 714 patients. The 729 Healthy photographs carry no lesion and are held back for condition 5.");
  s.addChart(pres.ChartType.bar, [{ name: "Lesions",
    labels: ["OPMD", "Normal variation", "Cancer"], values: [2032, 1186, 131] }],
    Object.assign({}, axisOpts, {
      x: MX, y: BODY_Y + 0.05, w: 6.3, h: 3.4, barDir: "bar", barGapWidthPct: 55,
      chartColors: [C.dk2, STONE, C.accent4],
      showValue: true, dataLabelPosition: "outEnd", dataLabelColor: C.dk2,
      dataLabelFontSize: 13, showLegend: false, valAxisHidden: true,
      valAxisMaxVal: 2400, showTitle: true, title: "Lesions per class",
      titleColor: C.dk2, titleFontFace: "+mn-lt", titleFontSize: 13, titleAlign: "left",
    }));

  const sx = MX + 6.9, sw = CW - 6.9;
  [["\u22485%", "of photographs would be silently misaligned if the EXIF rotation is ignored"],
   ["500 / 214", "patients in train and test \u2014 the split is by patient, never by image"],
   ["9", "lesions removed: 7 under 64 px at working size, 2 flagged by quality control"],
  ].forEach(([v, l], i) => {
    const y = BODY_Y + 0.08 + i * 1.16;
    txt(s, { text: v, opt: { x: sx, y, w: 1.95, h: 0.44, fontSize: 23, color: C.accent4,
      fontFace: T.headFontFace, valign: "top" } });
    txt(s, { text: l, opt: { x: sx + 2.0, y: y + 0.02, w: sw - 2.0, h: 0.9, fontSize: 12.5,
      color: C.dk2, lineSpacingMultiple: 1.14, valign: "top" } });
    if (i < 2) rule(s, sx, y + 0.98, sw);
  });

  panel(s, MX, 5.28, CW, 1.12, "FFFFFF");
  txt(s, { text: [
    { text: "How we score.  ", options: { bold: true, color: C.accent4 } },
    { text: "Every figure in this deck is a Dice or an IoU, computed by Part 1's metrics module. It also computes two boundary metrics, HD95 and NSD at a tolerance of 1% of the image diagonal; those are in appendix A8, because Dice cannot see how far a boundary wanders.", options: { color: C.dk1 } },
  ], opt: { x: MX + 0.34, y: 5.28, w: CW - 0.68, h: 1.12, fontSize: 13.5,
    lineSpacingMultiple: 1.18, valign: "middle" } });
  s.addNotes("The classes: OPMD dominates with 2,032, normal variation 1,186, and only 131 cancers - so anything we say about cancer rests on 131 lesions.\nThree traps. EXIF: phones store orientation in metadata, and about 5% of photographs stop matching their annotation if you ignore it, silently. The split is by patient, 500 against 214, so no patient appears on both sides. And quality control removed 9 lesions of 3,358.\nOn scoring: everything you will see is Dice or IoU. The same module computes HD95 and NSD, and appendix A8 has them - they matter because two masks can share a Dice of 0.80 while one tracks the edge and the other bulges a centimetre past it.");
}

/* =============================================================== SLIDE 8 */
{
  const s = newSlide("CONTENT", "PART 2  \u00b7  SPEAKER 2  \u00b7  MODELS AND PROMPTS",
    "Same architecture, different weights \u2014 and two kinds of prompt",
    "Tensor-by-tensor comparison against facebook/sam-vit-base; the full table is in appendix A1. Each model is fed the normalisation it was trained with \u2014 appendix A2.");
  const parts = [
    ["Image encoder", "0 of 177 tensors\nshared with SAM", "RETRAINED BY MEDSAM"],
    ["Prompt encoder", "17 of 17\nidentical to SAM", "FROZEN IN BOTH"],
    ["Mask decoder", "6 of 120 tensors\nshared with SAM", "RETRAINED BY MEDSAM"],
  ];
  const pw = (CW - 2 * 0.4) / 3;
  parts.forEach(([name, num, tag], i) => {
    const x = MX + i * (pw + 0.4);
    panel(s, x, BODY_Y + 0.02, pw, 1.92, i === 1 ? "FFFFFF" : C.lt2);
    txt(s, { text: name, opt: { x: x + 0.26, y: BODY_Y + 0.18, w: pw - 0.52, h: 0.38,
      fontSize: 17, color: C.dk1, fontFace: T.headFontFace, valign: "middle" } });
    txt(s, { text: num, opt: { x: x + 0.26, y: BODY_Y + 0.64, w: pw - 0.52, h: 0.7,
      fontSize: 14, color: C.dk2, lineSpacingMultiple: 1.14, valign: "top" } });
    txt(s, { text: tag, opt: { x: x + 0.26, y: BODY_Y + 1.46, w: pw - 0.52, h: 0.3,
      fontSize: 10, bold: true, charSpacing: 1.2, color: STONE } });
  });

  panel(s, MX, 3.68, 7.3, 2.38, "FFFFFF");
  txt(s, { text: "Both models are the same ViT-B network \u2014 315 parameter tensors in three blocks. Only the weights differ, so any gap we measure is training, not architecture.\n\nWe prompt them two ways: a box around the lesion, and corrective clicks. The prompt encoder is identical in both, so MedSAM's collapse on clicks cannot come from how the click is encoded.",
    opt: { x: MX + 0.34, y: 3.84, w: 6.62, h: 2.16, fontSize: 13.5, color: C.dk1,
      lineSpacingMultiple: 1.18, valign: "top" } });

  const tx = MX + 7.7, tw = CW - 7.7;
  statTile(s, tx, 3.68, tw, 1.16, "19 GB",
    "cached image embeddings \u2014 2,271 images \u00d7 2 models", 26);
  statTile(s, tx, 4.90, tw, 1.16, "140,658",
    "predictions: 3,349 lesions \u00d7 21 prompts \u00d7 2 models", 26);
  s.addNotes("My part. Two models, and what we hand them.\nBoth are the same network - a ViT-B SAM: an image encoder, a prompt encoder, a mask decoder, 315 tensors in all. What differs is the weights. MedSAM's image encoder shares nothing with SAM's, 0 tensors out of 177. Its decoder shares 6 of 120. But the prompt encoder is byte-identical in both, 17 out of 17, because both versions freeze it.\nThat last fact matters later: when MedSAM collapses on clicks, it cannot be because the click is encoded differently. It is encoded identically.\nWe prompt two ways: a box around the lesion, and corrective clicks.\nAnd a practical point - the image embedding is the expensive half of a forward pass, so we compute it once per image per model and cache it: 19 GB. That is what makes 140,658 predictions affordable, twenty-one prompts per lesion for each model.");
}

/* =============================================================== SLIDE 7 */
{
  const s = newSlide("CONTENT", "PART 2  \u00b7  SPEAKER 2  \u00b7  CONDITION 1 \u2014 IS THE MASK GOOD ENOUGH?",
    "MedSAM outlines 79% of cancers well",
    "Good means Dice 0.8 or more, the acceptable level in the project brief. The box is taken from the expert's outline, so these numbers are optimistic. 3,349 lesions, of which 131 cancers. Full breakdown in appendix A3.");
  s.addImage({ path: path.join(ASSETS, "deck_bands.png"),
    x: MX, y: BODY_Y + 0.22, w: 9.0, h: 9.0 / 2.930,
    objectName: "one good, one partly right and one wrong mask" });

  const sx = MX + 9.4, sw = CW - 9.4;
  statTile(s, sx, BODY_Y + 0.05, sw, 1.56, "79%", "of cancer masks are good with MedSAM, against 66% for SAM", 30);
  statTile(s, sx, BODY_Y + 1.74, sw, 1.56, "0.8%", "of cancer masks are wrong, against 8.4% for SAM", 30);
  statTile(s, sx, BODY_Y + 3.43, sw, 1.56, "0.86", "mean Dice on cancers, against 0.80 for SAM", 30);

  txt(s, { text: "The most serious class is the best segmented \u2014 cancers here are larger and more sharply bounded.",
    opt: { x: MX, y: 5.26, w: 9.0, h: 0.5, fontSize: 13.5, bold: true, color: C.accent4,
      lineSpacingMultiple: 1.12 } });
  s.addNotes("Condition one: is the mask good enough? We give each model the exact box and measure Dice against the expert's outline.\nHere is what the three quality bands actually look like. On the left a good mask, Dice 0.92 - the expert would accept that with a nudge. In the middle a partly right one at 0.66: the model found part of the lesion and missed the rest. On the right a wrong one at 0.05, where the model latched onto the wrong structure entirely.\nHow often does each happen? With MedSAM, 79 per cent of cancer masks are good, against 66 for SAM, and under 1 per cent are wrong against 8.4. Mean Dice on cancers is 0.86.\nThe most serious class is the best segmented, which is the right way round for this project. Probably because cancers here are bigger and more sharply bounded.\nCaveat: the box comes from the expert's own outline, so this is optimistic. That is exactly what condition two tests.");
}

/* =============================================================== SLIDE 8 */
{
  const s = newSlide("CONTENT", "PART 2  \u00b7  SPEAKER 2  \u00b7  CONDITION 2 \u2014 DOES IT SURVIVE A ROUGH BOX?",
    "MedSAM wins with boxes, and the gap grows",
    "Each edge of the box is moved by up to 10% or 20% of its size, ten times over. 3,349 lesions, paired lesion by lesion, 21 predictions per lesion per model.");
  const cats = ["Exact box", "Box moved by 10%", "Box moved by 20%"];
  s.addChart(pres.ChartType.bar, [
    { name: "SAM", labels: cats, values: [0.713, 0.678, 0.589] },
    { name: "MedSAM", labels: cats, values: [0.792, 0.759, 0.691] },
  ], Object.assign({}, axisOpts, {
    x: MX, y: BODY_Y + 0.05, w: 8.5, h: 4.1, barDir: "col", barGapWidthPct: 60,
    chartColors: [C.accent1, C.accent2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelColor: C.dk2,
    dataLabelFontSize: 12, dataLabelFormatCode: "0.000",
    showLegend: true, legendPos: "b", legendColor: C.accent3, legendFontSize: 11,
    legendFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 0.9,
    valAxisLabelFormatCode: "0.0", showTitle: true, title: "Mean Dice",
    titleColor: C.dk2, titleFontFace: "+mn-lt", titleFontSize: 13, titleAlign: "left",
  }));
  const sx = MX + 8.9, sw = CW - 8.9;
  statTile(s, sx, BODY_Y + 0.05, sw, 1.28, "+0.079", "Dice gained by MedSAM with the exact box", 30);
  statTile(s, sx, BODY_Y + 1.46, sw, 1.28, "+0.102", "gained once the box is moved by 20%", 30);
  statTile(s, sx, BODY_Y + 2.87, sw, 1.28, "60%", "more movement in SAM's output under the same shake", 30);
  s.addNotes("Condition two. The box in the annotation file fits the lesion perfectly, which no clinician draws. So we move each edge by up to 10 or 20 per cent of its size, ten times, and measure again.\nBlue is SAM, amber MedSAM. With the exact box MedSAM is at 0.79 against 0.71. As the box degrades both lose, but SAM loses faster: the gap widens from 0.079 to 0.102. And under the same shake, SAM's output moves about 60 per cent more than MedSAM's.\nThat stability is not cosmetic. A tool that changes its answer when you redraw the same box is a tool people stop trusting. It is also what makes condition four possible, as you will see.");
}

/* =============================================================== SLIDE 9 */
{
  const s = newSlide("CONTENT", "PART 2  \u00b7  SPEAKER 2  \u00b7  CONDITION 3 \u2014 IS CORRECTING IT CHEAP?",
    "With clicks the roles flip, so use both models",
    "A simulated annotator that knows the ground truth, so this is a lower bound on real effort; capped at 20 clicks. MedSAM was trained on boxes only \u2014 we infer this from its training script, we did not prove it by ablation.");
  const cats = ["1", "3", "5", "7", "10", "14", "20"];
  s.addChart(pres.ChartType.line, [
    { name: "SAM", labels: cats, values: [0.461, 0.708, 0.811, 0.855, 0.882, 0.893, 0.898] },
    { name: "MedSAM", labels: cats, values: [0.105, 0.267, 0.355, 0.401, 0.433, 0.441, 0.428] },
  ], Object.assign({}, axisOpts, {
    x: MX, y: BODY_Y + 0.05, w: 8.5, h: 3.65, chartColors: [C.accent1, C.accent2],
    lineSize: 3, lineSmooth: false, showLegend: true, legendPos: "b",
    legendColor: C.accent3, legendFontSize: 11, legendFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0",
    showTitle: true, title: "Mean Dice after N clicks", titleColor: C.dk2,
    titleFontFace: "+mn-lt", titleFontSize: 13, titleAlign: "left",
    catAxisTitle: "clicks", showCatAxisTitle: true, catAxisTitleColor: C.accent3,
    catAxisTitleFontSize: 11, catAxisTitleFontFace: "+mn-lt",
  }));
  const sx = MX + 8.9, sw = CW - 8.9;
  statTile(s, sx, BODY_Y + 0.05, sw, 1.72, "7 clicks", "median for SAM to reach IoU 0.80, and 85% of lesions get there", 30);
  statTile(s, sx, BODY_Y + 1.90, sw, 1.72, "4%", "of lesions reach it with MedSAM, which collapses from the first click", 30);

  panel(s, MX, 5.42, CW, 0.92, "FFFFFF");
  txt(s, { text: "The two models are complementary, not competing: MedSAM gives the better first mask from a box, SAM takes the corrections.",
    opt: { x: MX + 0.34, y: 5.42, w: CW - 0.68, h: 0.92, fontSize: 15, bold: true,
      color: C.accent4, valign: "middle" } });
  s.addNotes("Condition three: how much work does the expert actually do? We simulate an annotator who corrects the model by clicking on the errors.\nSAM works well: Dice more than doubles in three clicks, passes 0.80 at five, flat after seven. Median seven clicks, 85 per cent of lesions converge.\nMedSAM collapses. It fails from the first click, only 4 per cent converge, and after click 14 it actually gets worse. From its published training script, MedSAM was trained with boxes only, so clicks are outside anything it learned. We infer that; we did not prove it by ablation.\nThis is the finding that shapes the tool: the two models are complementary, not competing. MedSAM for the first mask, SAM for the corrections.");
}

/* ========================================================= SLIDE 9b  STRETCH 1 */
{
  const s = newSlide("CONTENT", "PART 2  \u00b7  SPEAKER 2  \u00b7  STRETCH GOAL \u2014 TRAINING THE DECODER",
    "Half an hour of training erases MedSAM\u2019s advantage",
    "The brief lists this as a stretch goal. Image encoder and prompt encoder frozen; only the 4,058,340-parameter mask decoder is trained, on Dice + cross-entropy against Part 1\u2019s masks. Same box prompt as every zero-shot run, so the only thing that changes is the weights. Scored in the same work frame, by the same metrics module.");

  s.addChart(pres.ChartType.bar, [
    { name: "Zero-shot", labels: ["SAM", "MedSAM"], values: [0.7090, 0.7906] },
    { name: "Fine-tuned decoder", labels: ["SAM", "MedSAM"], values: [0.8485, 0.8416] },
  ], Object.assign({
    x: MX, y: BODY_Y + 0.04, w: 7.08, h: 3.62,
    barDir: "col", barGapWidthPct: 60, barGrouping: "clustered",
    chartColors: ["9CA3AF", "1F2937"],
    showValue: true, dataLabelPosition: "outEnd", dataLabelColor: C.dk2,
    dataLabelFontSize: 11, dataLabelFormatCode: "0.000",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25,
    showLegend: true, legendPos: "b", legendColor: C.accent3, legendFontSize: 11,
    legendFontFace: "+mn-lt",
    showTitle: true, title: "Mean Dice on the 1,019 held-out test lesions",
    titleColor: C.dk2, titleFontSize: 13, titleFontFace: "+mn-lt",
  }, axisOpts));

  const RX = MX + 7.38, RW = CW - 7.38;
  panel(s, RX, BODY_Y + 0.04, RW, 2.12, "FFFFFF");
  txt(s, { text: "Both models improve, and both intervals exclude zero. But the number that matters is what happens between them.\n\nOn these 1,019 test lesions MedSAM leads by 0.082 zero-shot. Once both decoders are trained, SAM leads by 0.007. The gap does not reverse so much as disappear.",
    opt: { x: RX + 0.3, y: BODY_Y + 0.2, w: RW - 0.6, h: 1.7, fontSize: 13.5,
      color: C.dk1, lineSpacingMultiple: 1.2, valign: "top" } });

  [["+0.1395", "SAM, paired gap. 95% CI [+0.128, +0.152], better on 86.5% of lesions"],
   ["+0.0510", "MedSAM, paired gap. 95% CI [+0.046, +0.056], better on 78.9%"]
  ].forEach(([big, small], i) => {
    const y = BODY_Y + 2.22 + i * 0.76;
    panel(s, RX, y, RW, 0.68, C.lt2);
    txt(s, { text: big, opt: { x: RX + 0.26, y, w: 1.42, h: 0.68, fontSize: 21,
      color: C.accent4, fontFace: T.headFontFace, valign: "middle" } });
    txt(s, { text: small, opt: { x: RX + 1.74, y: y + 0.04, w: RW - 2.0, h: 0.6,
      fontSize: 10.5, color: C.dk2, lineSpacingMultiple: 1.1, valign: "middle" } });
  });

  panel(s, MX, 5.42, CW, 0.92, "FFFFFF");
  txt(s, { text: [
    { text: "Dice \u2265 0.8, the brief\u2019s bar: 43.9% \u2192 77.0% of lesions for SAM, 54.0% \u2192 74.7% for MedSAM. ",
      options: { bold: true, color: C.accent4 } },
    { text: "From one box, no corrective clicks.", options: { color: C.dk1 } },
  ], opt: { x: MX + 0.34, y: 5.42, w: CW - 0.68, h: 0.92, fontSize: 14.5,
    valign: "middle", lineSpacingMultiple: 1.14 } });

  s.addNotes("The brief lists two stretch goals. This is the first: fine-tune the mask decoder on a small training subset.\nWe could do it cheaply because the image encoder is already cached. It stays frozen, the prompt encoder stays frozen, and only the decoder trains - four million parameters out of ninety-four. Student 1's patient-level split, 2,140 lesions to train on, 190 held out to pick the epoch, and the 1,019 test lesions read once at the end.\nSAM gains 0.139, MedSAM 0.051. Both are real; both confidence intervals exclude zero.\nBut look at what that does to our headline. Zero-shot, MedSAM was ahead by 0.082 - that is the result on the earlier slides. After half an hour of training, SAM is ahead by 0.007. The interval excludes zero, so it is measurable, but seven thousandths of Dice is nothing you can see. The honest statement is not that SAM wins: it is that MedSAM's medical pre-training buys exactly what a short decoder training buys, and no more.\nAnd they converge to the same place, 0.84 to 0.85, which suggests the ceiling is set by the task and the ground truth, not by the model.\n[If asked why not fine-tune the encoder too: 8 GB of GPU, and the cache would have to be rebuilt every epoch. That is the next experiment, not this one.]");
}

/* =============================================================== SLIDE 10 */
{
  const s = newSlide("CONTENT", "PART 3  \u00b7  SPEAKER 3  \u00b7  CONDITION 4 \u2014 DOES IT FLAG ITS OWN MISTAKES?",
    "Check the 20% most uncertain masks, find 6 bad ones in 10",
    "Shake the box by 10%, ten times, and compare the ten masks: this needs no expert outline, which is the whole point. AUROC and triage for Dice below 0.5. Only 109 bad masks for MedSAM, so those numbers are less stable. The triage curves and both thresholds are in appendix A4.");
  s.addImage({ path: path.join(ASSETS, "deck_jitter.png"),
    x: MX, y: BODY_Y + 0.22, w: 8.3, h: 8.3 / 2.320,
    objectName: "ten masks for a confident lesion and a hesitant one" });

  const sx = MX + 8.7, sw = CW - 8.7;
  statTile(s, sx, BODY_Y + 0.05, sw, 1.62, "0.83",
    "AUROC of SAM's own confidence \u2014 already good, so our score adds little there", 30);
  statTile(s, sx, BODY_Y + 1.81, sw, 1.62, "0.62 \u2192 0.76",
    "MedSAM's confidence is weak; shaking the box beats it clearly", 26);
  statTile(s, sx, BODY_Y + 3.57, sw, 1.62, "6 in 10",
    "bad masks found by reviewing the most uncertain fifth, against 2 in 10 at random", 30);

  txt(s, { text: "The score is computed without any expert outline. We then check it against one, three ways: Spearman \u22120.44 with true Dice, the AUROC above, and the triage curve.",
    opt: { x: MX, y: 5.42, w: 8.3, h: 0.86, fontSize: 13.5, bold: true, color: C.accent4,
      lineSpacingMultiple: 1.16 } });
  s.addNotes("Condition four: does the model know when it is wrong? We take the box, shake it by 10 per cent, and ask the model ten times.\nOn the left, two real lesions. For the first, the ten masks land on top of each other - you see a single line. For the second, they scatter. No expert outline is involved anywhere in that measurement, which matters: in real use we do not have one.\nOn the right, the payoff. Sort masks from most to least uncertain and let the expert read them in that order. At 20 per cent of the masks, about six bad ones in ten are found, against two in ten by chance.\nNow the honest part. For SAM, its own confidence is already a strong signal, AUROC 0.83, and our score does not beat it. For MedSAM the confidence is weak at 0.62 and ours reaches 0.76. So the method earns its place on MedSAM - which is the model we want for the first mask anyway.");
}

/* =============================================================== SLIDE 11 */
{
  const s = newSlide("CONTENT", "PART 3  \u00b7  SPEAKER 3  \u00b7  CONDITION 5 \u2014 DOES IT INVENT LESIONS?",
    "On a healthy mouth, the model outlines the tongue",
    "729 Healthy photographs, 16,026 predictions. The random boxes are not the same size across groups (9%, 3% and 15% of the oral cavity), so the group comparison is approximate.");
  s.addImage({ path: path.join(ASSETS, "healthy_examples.png"),
    x: MX, y: BODY_Y + 0.30, w: 8.3, h: 8.3 / 2.824,
    objectName: "three healthy mouths where SAM outlined the tongue" });

  const sx = MX + 8.7, sw = CW - 8.7;
  txt(s, { text: "The models have no \u2018nothing here\u2019 answer. Given a box they always return a mask: on 729 healthy photographs SAM returned an empty one five times.",
    opt: { x: sx, y: BODY_Y + 0.18, w: sw, h: 1.3, fontSize: 14, color: C.dk1,
      lineSpacingMultiple: 1.16, valign: "top" } });
  rule(s, sx, BODY_Y + 1.6, sw);
  txt(s, { text: "But it is not inventing tissue. It is segmenting a real, well-bounded object that simply is not a lesion \u2014 and it is right to be confident about it.",
    opt: { x: sx, y: BODY_Y + 1.76, w: sw, h: 1.3, fontSize: 14, color: C.dk1,
      lineSpacingMultiple: 1.16, valign: "top" } });
  statTile(s, sx, BODY_Y + 3.12, sw, 1.3, "0.80 vs 0.79",
    "confidence on a healthy mouth against a lesion image: no help at all", 23);
  txt(s, { text: "SAM has no notion of \u2018lesion\u2019 \u2014 it separates objects. A confident mask is not evidence of a lesion.",
    opt: { x: MX, y: 5.08, w: 8.3, h: 0.62, fontSize: 13.5, bold: true, color: C.accent4,
      lineSpacingMultiple: 1.14 } });
  s.addNotes("Condition five: what happens on a mouth with no lesion? We draw random boxes on the 729 healthy photographs, matched in size to real lesion boxes relative to the oral cavity.\nThe models always return a mask - SAM returned an empty one five times out of 3,645. And the confidence barely moves: 0.80 on a healthy mouth against 0.79 on a lesion image prompted at random.\nNow look at what it actually drew. These are the three healthy prompts where SAM was most confident, and every one is the tongue, outlined cleanly, with a confidence above one.\nSo it is not hallucinating tissue. It is doing its job - separating the most salient object in the box - on a question nobody asked it. SAM has no notion of a lesion. That is why a confident mask cannot be read as a detection, and why a human has to stay in the loop.");
}

/* =============================================================== SLIDE 12 */
{
  const s = newSlide("CONTENT", "PART 3  \u00b7  SPEAKER 3  \u00b7  WHERE IT FAILS", "Where both models fail, and what the score misses",
    "Failure types from an inspection of the worst masks. Photograph: expert outline in green, SAM in the middle, MedSAM on the right.");
  s.addImage({ path: path.join(ASSETS, "failure_thin.jpg"),
    x: MX, y: BODY_Y + 0.2, w: 7.4, h: 7.4 / 2.078,
    objectName: "a thin lesion along the gum where both models return a blob" });
  const sx = MX + 7.8, sw = CW - 7.8;
  txt(s, { text: "Two failures keep coming back", opt: { x: sx, y: BODY_Y + 0.2,
    w: sw, h: 0.36, fontSize: 15, bold: true, color: C.dk1 } });
  ["Tiny lesions, a few pixels across",
   "Thin, elongated lesions along the gum, where both models return a compact blob",
  ].forEach((t, i) => {
    const y = BODY_Y + 0.74 + i * 0.86;
    txt(s, { text: "\u2014", opt: { x: sx, y, w: 0.28, h: 0.3, fontSize: 14, color: C.accent4 } });
    txt(s, { text: t, opt: { x: sx + 0.3, y, w: sw - 0.3, h: 0.78, fontSize: 13,
      color: C.dk2, lineSpacingMultiple: 1.16, valign: "top" } });
  });
  statTile(s, sx, BODY_Y + 2.62, sw, 1.66, "13 of 30",
    "of SAM's worst masks fall in the most uncertain fifth. The other 17 are confident mistakes the score cannot see.", 26);
  txt(s, { text: "The example on the left is the second type: both models return a blob where the lesion is a thin strip (Dice 0.00 and 0.01).",
    opt: { x: MX, y: 5.36, w: 7.4, h: 0.6, fontSize: 12.5, color: C.accent3,
      lineSpacingMultiple: 1.14 } });
  s.addNotes("Two failure types keep coming back. Tiny lesions, a few pixels across. And thin, elongated lesions along the gum, where both models return a compact blob - the example on the left, where SAM scores 0.00 and MedSAM 0.01.\nAnd here is the limit of the triage. Of the thirty worst masks SAM produced, thirteen land in the most uncertain fifth, so the score does find them. The other seventeen are confident mistakes: the model is sure, the ten shaken boxes agree with each other, and the mask is still wrong. No uncertainty score built this way can see those.");
}


/* =============================================================== SLIDE 13 */
{
  const s = newSlide("CONTENT", "ALL THREE PARTS TOGETHER",
    "The tool these five answers describe", null);
  const steps = [
    ["1", "The clinician draws\na rough box", "No detector needed, and\nthe box can be sloppy.", "PART 2 \u00b7 CONDITION 2"],
    ["2", "A trained decoder\ndrafts the mask", "Dice 0.85 either way; untrained,\nMedSAM leads by 0.079.", "PART 2 \u00b7 CONDITIONS 1\u20132 + STRETCH"],
    ["3", "Box-shaking flags\nthe doubtful fifth", "6 bad masks in 10 surface\nthere, with no ground truth.", "PART 3 \u00b7 CONDITION 4"],
    ["4", "The expert fixes it\nwith SAM clicks", "Median 7 clicks, where\nMedSAM never converges.", "PART 2 \u00b7 CONDITION 3"],
  ];
  const w = (CW - 3 * 0.46) / 4;
  steps.forEach(([n, title, why, tag], i) => {
    const x = MX + i * (w + 0.46);
    panel(s, x, BODY_Y + 0.08, w, 3.02, (i === 1 || i === 3) ? C.lt2 : "FFFFFF");
    txt(s, { text: n, opt: { x: x + 0.26, y: BODY_Y + 0.24, w: 0.6, h: 0.5,
      fontSize: 26, color: C.accent4, fontFace: T.headFontFace, valign: "middle" } });
    txt(s, { text: title, opt: { x: x + 0.26, y: BODY_Y + 0.84, w: w - 0.52, h: 0.86,
      fontSize: 15.5, color: C.dk1, lineSpacingMultiple: 1.14, valign: "top" } });
    rule(s, x + 0.26, BODY_Y + 1.78, w - 0.52);
    txt(s, { text: why, opt: { x: x + 0.26, y: BODY_Y + 1.90, w: w - 0.52, h: 0.72,
      fontSize: 11.5, color: C.accent3, lineSpacingMultiple: 1.14, valign: "top" } });
    txt(s, { text: tag, opt: { x: x + 0.26, y: BODY_Y + 2.66, w: w - 0.52, h: 0.28,
      fontSize: 9.5, bold: true, charSpacing: 1.1, color: C.accent4, valign: "middle" } });
    if (i < 3) {
      txt(s, { text: "\u2192", opt: { x: x + w + 0.02, y: BODY_Y + 1.30, w: 0.42, h: 0.5,
        fontSize: 20, color: C.accent5, align: "center", valign: "middle" } });
    }
  });
  panel(s, MX, 4.92, CW, 0.96, "FFFFFF");
  txt(s, { text: [
    { text: "A human sees every mask. ", options: { bold: true, color: C.accent4 } },
    { text: "Condition 5 says the models never answer \u2018nothing here\u2019 \u2014 and every number above was measured against Part 1\u2019s ground truth.",
      options: { color: C.dk1 } },
  ], opt: { x: MX + 0.34, y: 4.92, w: CW - 0.68, h: 0.96, fontSize: 15,
    valign: "middle", lineSpacingMultiple: 1.16 } });
  txt(s, { text: "Every step is chosen by one of the five results, not by preference. We did not build or time this tool: it is what the measurements support.",
    opt: { x: MX, y: 6.06, w: CW, h: 0.5, fontSize: 11.5, color: C.accent3,
      lineSpacingMultiple: 1.12 } });
  s.addNotes("Put the five answers together and they describe one specific tool.\nThe clinician draws a rough box - no detector is needed, and condition two says the box can be sloppy. A model with a trained decoder drafts the mask - either one, since fine-tuning brings them within 0.007 of each other at 0.85. If you cannot train, use MedSAM, which leads by 0.079 untrained and degrades more slowly. Box-shaking then flags the most doubtful fifth, which contains about six bad masks in ten and costs no ground truth. And the expert corrects with SAM clicks, because SAM converges in seven and MedSAM essentially never does.\nEvery step is picked by a measurement, not by preference. And because of condition five, a human sees every mask: the tool drafts and triages, it does not decide.\nI want to be explicit: we did not build this tool and we did not time it. This is what our results support, not something we demonstrated end to end.");
}

/* ======================================================== SLIDE 13b  STRETCH 2 */
{
  const s = newSlide("CONTENT", "ALL THREE PARTS TOGETHER  \u00b7  STRETCH GOAL \u2014 THE DEMO",
    "The tool, actually running",
    "scripts/demo_app.py, served on localhost. Nothing is uploaded: no public link is created and no photograph leaves the machine. The screenshot is a real run on a held-out test lesion, not a mock-up.");
  s.addImage({ path: path.join(ASSETS, "deck_demo.png"),
    x: MX, y: BODY_Y + 0.06, w: 7.10, h: 7.10 / 1.739,
    objectName: "demo screenshot" });

  const RX = MX + 7.40, RW = CW - 7.40;
  panel(s, RX, BODY_Y + 0.06, RW, 2.36, "FFFFFF");
  txt(s, { text: "Draw over the lesion; the rectangle around the strokes is the prompt. Pick any of the four models \u2014 both checkpoints, zero-shot or with the trained decoder.\n\nThe second tab takes corrective clicks instead, accumulating them exactly as the NoC experiment does.",
    opt: { x: RX + 0.28, y: BODY_Y + 0.22, w: RW - 0.56, h: 2.04, fontSize: 12.5,
      color: C.dk1, lineSpacingMultiple: 1.2, valign: "top" } });

  [["Its own confidence", "the IoU the model predicts for the mask it just made"],
   ["Its own doubt", "unc_iou over ten redrawn boxes \u2014 Part 3\u2019s score, live"],
   ["The truth, when known", "Dice against Part 1\u2019s outline, drawn in green"]
  ].forEach(([h, d], i) => {
    const y = BODY_Y + 2.58 + i * 0.84;
    txt(s, { text: h, opt: { x: RX, y, w: RW, h: 0.28, fontSize: 12.5, bold: true,
      color: C.accent4, valign: "middle" } });
    txt(s, { text: d, opt: { x: RX, y: y + 0.3, w: RW, h: 0.5, fontSize: 11,
      color: C.accent3, lineSpacingMultiple: 1.12, valign: "top" } });
  });

  panel(s, MX, 5.78, 7.10, 0.70, C.lt2);
  txt(s, { text: "First prompt on a photograph: 0.75 s, the encoder runs. Every one after: 0.29 s.",
    opt: { x: MX + 0.3, y: 5.78, w: 6.50, h: 0.70, fontSize: 12.5, color: C.dk1,
      valign: "middle", lineSpacingMultiple: 1.12 } });

  s.addNotes("The second stretch goal: a demo where a user draws a box and gets a mask.\nThis is a real run, on a lesion from the held-out test split. You draw over the lesion, the rectangle around your strokes becomes the box, and you choose which of the four models answers - SAM or MedSAM, zero-shot or with the decoder we just trained.\nWhat it shows beside the mask is the point. The model's own predicted confidence. Part 3's uncertainty score, computed live by redrawing the box ten times. And, when the photograph is one of ours, the Dice against the expert's outline in green - so the demo can be checked rather than believed.\nThe first prompt on a photograph costs three quarters of a second because the image encoder has to run. Every prompt after that costs under a third of a second, because the embedding is held in memory. That is what makes it usable as an annotation front end.\n[It runs on localhost only. We did not create a public link - these are clinical photographs.]");
}

/* =============================================================== SLIDE 14 */
{
  const s = newSlide("CONTENT", "THE VERDICT", "So, can we use them?", null);
  const rows = [
    [tblHead("CONDITION"), tblHead("MET?"), tblHead("EVIDENCE")],
    [tblCell("1   The mask is good enough"), tblCell("Yes, once trained", { bold: true, color: C.accent4 }),
      tblCell("Untrained, MedSAM 0.79. With a trained decoder, 0.85 either way, and 77% of lesions clear 0.8.")],
    [tblCell("2   It survives a rough box"), tblCell("Partly", { bold: true, color: C.accent4 }),
      tblCell("Both lose accuracy. At 20% jitter: SAM \u22120.12, MedSAM \u22120.10.")],
    [tblCell("3   Correcting it is cheap"), tblCell("With SAM only", { bold: true, color: C.accent4 }),
      tblCell("SAM: median 7 clicks, 85% converge. MedSAM: 4% converge.")],
    [tblCell("4   It flags its own mistakes"), tblCell("Partly", { bold: true, color: C.accent4 }),
      tblCell("The most uncertain fifth holds about 6 bad masks in 10, against 2 at random.")],
    [tblCell("5   It invents no lesions"), tblCell("No", { bold: true, color: C.accent4 }),
      tblCell("A mask on every healthy mouth, at almost the same confidence.")],
  ];
  s.addTable(rows, { x: MX, y: BODY_Y, w: CW, colW: [3.5, 2.3, CW - 5.8], rowH: 0.56,
    border: { type: "solid", color: RULE, pt: 1 }, fill: { color: "FFFFFF" },
    autoPage: false });
  panel(s, MX, 5.30, CW, 0.96, C.lt2);
  txt(s, { text: "Four conditions out of five, and the fifth is why the expert stays. A drafting assistant \u2014 not an autonomous detector.\nWhich checkpoint matters far less than whether its decoder has seen these mouths.",
    opt: { x: MX + 0.34, y: 5.30, w: CW - 0.68, h: 0.96, fontSize: 17, color: C.dk1,
      bold: true, valign: "middle" } });
  s.addNotes("The five conditions, answered.\nOne, is the mask good enough? Untrained, mostly: MedSAM averages 0.79. With the decoder trained, yes - 0.85 for either model, and 77 per cent of lesions clear the 0.8 bar. That is the stretch-goal result, and it changes this row.\nTwo, does it survive a rough box? Partly. Both models lose; at 20 per cent jitter SAM loses 0.12 and MedSAM 0.10.\nThree, is correcting it cheap? With SAM, yes. With MedSAM, no.\nFour, does it flag its own mistakes? Partly, and mainly on MedSAM.\nFive, does it invent lesions? Yes, it does - so that condition fails.\nFour out of five, and the one that fails is precisely why a human stays in the loop. A drafting assistant, not an autonomous detector.");
}

/* =============================================================== SLIDE 15 */
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("WHAT WE TAKE AWAY", { placeholder: "kicker" });
  s.addText("Four things to remember", { placeholder: "title" });
  [
    "Yes, as a drafting assistant. Training only the decoder takes 77% of lesions past Dice 0.8, from one box.",
    "MedSAM\u2019s edge is a head start, not a ceiling: on the test split, +0.082 untrained and \u22120.007 once both decoders are trained.",
    "Shaking the box says which 20% of masks to check first \u2014 about 6 bad ones in 10, with no expert outline needed.",
    "Never alone. The models outline healthy mouths too, so the expert stays responsible for every mask.",
  ].forEach((p, i) => {
    const y = 2.02 + i * 0.84;
    txt(s, { text: String(i + 1), opt: { x: MX, y, w: 0.5, h: 0.5, fontSize: 24,
      color: COPPER_LIGHT, fontFace: T.headFontFace, valign: "middle" } });
    txt(s, { text: p, opt: { x: MX + 0.62, y, w: CW - 1.4, h: 0.6, fontSize: 16.5,
      color: "F3F4F6", valign: "middle", lineSpacingMultiple: 1.1 } });
  });
  rule(s, MX, 5.62, CW, "374151");
  txt(s, { text: "Limits   The box comes from the expert's outline, so accuracy is optimistic. One dataset, one annotator, 131 cancers. The trained decoder has learned that annotator's style and we have not tested it anywhere else. The simulated clicker knows the answer. We measured masks, clicks and review share \u2014 not minutes.",
    opt: { x: MX, y: 5.8, w: CW, h: 0.72, fontSize: 12, color: "9CA3AF",
      lineSpacingMultiple: 1.14, valign: "top" } });
  txt(s, { text: "Thank you \u2014 questions?", opt: { x: MX, y: 6.62, w: CW, h: 0.4,
    fontSize: 15, color: COPPER_LIGHT } });
  s.addNotes("Four messages.\nOne: yes, as a drafting assistant - and training just the decoder takes 77 per cent of lesions past 0.8 from a single box.\nTwo: MedSAM's edge is a head start, not a ceiling. On the held-out test split it leads by 0.082 untrained and trails by 0.007 once both decoders have seen these mouths. The 0.079 on the earlier slides is the same gap measured over all 3,349 lesions - same finding, larger set. For corrective clicks, SAM remains the only option.\nThree: shaking the box tells the expert which fifth to check, and finds about six bad masks in ten with no ground truth.\nFour: never alone. The models outline healthy mouths too.\nAnd the honest reminder: we measured masks, clicks and review share, not minutes saved. Timing real annotators is the next step. Thank you.");
}

/* ========================================================= APPENDIX OPENER */
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("APPENDIX", { placeholder: "kicker" });
  s.addText("Backup slides", { placeholder: "title" });
  txt(s, { text: "Not presented. These answer the questions that usually follow.",
    opt: { x: MX, y: 1.92, w: CW, h: 0.4, fontSize: 16, color: "D1D5DB" } });
  [["A1", "Which MedSAM did you use?"],
   ["A2", "Why a different normalisation per model?"],
   ["A3", "Accuracy, class by class"],
   ["A4", "What reviewing the top 20% finds"],
   ["A5", "Which uncertainty score, at both thresholds"],
   ["A6", "References and checkpoint provenance"],
   ["A7", "How the decoder was trained, and what it cost"],
   ["A8", "Boundary accuracy, which Dice cannot see"],
  ].forEach(([n, t], i) => {
    const y = 2.76 + i * 0.62;
    txt(s, { text: n, opt: { x: MX, y, w: 0.7, h: 0.42, fontSize: 15,
      color: COPPER_LIGHT, fontFace: T.headFontFace, valign: "middle" } });
    txt(s, { text: t, opt: { x: MX + 0.78, y, w: CW - 1.0, h: 0.42, fontSize: 15.5,
      color: "E5E7EB", valign: "middle" } });
  });
  s.addNotes("Appendix. Not presented.");
}

/* ================================================================ A1 */
{
  const s = newSlide("CONTENT", "APPENDIX A1", "Which MedSAM did you use?",
    "All 315 parameter tensors compared against facebook/sam-vit-base. The prompt encoder is byte-identical across all three checkpoints (17/17), consistent with both MedSAM versions freezing it \u2014 which is why the click results behave as they do.");
  const rows = [
    [tblHead("CHECKPOINT"), tblHead("PART"), tblHead("IDENTICAL TO SAM"), tblHead("MAX ABS. DIFFERENCE")],
    [tblCell("wanglab / medsam-vit-base"), tblCell("vision encoder"),
      tblCell("177 / 177", { bold: true, color: C.accent4 }), tblCell("0.000")],
    [tblCell(""), tblCell("mask decoder"), tblCell("24 / 120"), tblCell("0.196")],
    [tblCell("flaviagiammarino / medsam-vit-base", { bold: true }), tblCell("vision encoder"),
      tblCell("0 / 177", { bold: true, color: C.accent4 }), tblCell("5.432")],
    [tblCell("\u2190 the one we use", { color: C.accent3, italic: true }), tblCell("mask decoder"),
      tblCell("6 / 120"), tblCell("5.161")],
  ];
  s.addTable(rows, { x: MX, y: BODY_Y, w: CW, colW: [4.4, 2.5, 2.6, CW - 9.5],
    border: { type: "solid", color: RULE, pt: 1 }, fill: { color: "FFFFFF" },
    autoPage: false });
  panel(s, MX, 4.22, CW, 1.94, C.lt2);
  txt(s, { text: "The wanglab checkpoint carries SAM's image encoder unchanged, matching the April 2023 preprint, which freezes the encoders and fine-tunes only the decoder. The flaviagiammarino checkpoint has a retrained image encoder, matching the published paper, whose training script optimises encoder and decoder together. We use the latter and cite the published paper.\n\nHad we used the former, MedSAM's embeddings would have been bit-identical to SAM's \u2014 a comparison of SAM with itself.",
    opt: { x: MX + 0.34, y: 4.38, w: CW - 0.68, h: 1.64, fontSize: 12.5, color: C.dk2,
      lineSpacingMultiple: 1.16, valign: "top" } });
  s.addNotes("Appendix A1. Not presented.");
}

/* ================================================================ A2 */
{
  const s = newSlide("CONTENT", "APPENDIX A2", "Why a different normalisation per model?",
    "Measured on 60 lesions in a 2x2 of normalisation against geometry, comparing MedSAM against itself so that no difference can be attributed to the model. Paired per lesion.");
  const rows = [
    [tblHead("FACTOR"), tblHead("PAIRED EFFECT ON DICE"), tblHead("95% CI")],
    [tblCell("min-max instead of ImageNet normalisation"),
      tblCell("+0.044", { bold: true, color: C.accent4 }), tblCell("[+0.019, +0.070]")],
    [tblCell("letterbox instead of squashing to a square"),
      tblCell("+0.008"), tblCell("[\u22120.006, +0.021]")],
  ];
  s.addTable(rows, { x: MX, y: BODY_Y, w: CW, colW: [6.0, 3.2, CW - 9.2],
    border: { type: "solid", color: RULE, pt: 1 }, fill: { color: "FFFFFF" },
    autoPage: false });
  panel(s, MX, 3.64, CW, 2.0, C.lt2);
  txt(s, { text: "The normalisation matters and the geometry does not. We use ImageNet statistics for SAM and per-image min-max scaling for MedSAM, which is what each checkpoint was trained with, and we keep the letterbox geometry for both.\n\nFeeding MedSAM ImageNet statistics would have cost it 0.044 Dice for a reason unrelated to medical knowledge, in the very comparison this project exists to make.\n\nMedSAM's own inference code squashes the image to a square; we found no advantage to that, and the letterbox avoids distorting photographs that run to 2.2:1.",
    opt: { x: MX + 0.34, y: 3.80, w: CW - 0.68, h: 1.74, fontSize: 13, color: C.dk2,
      lineSpacingMultiple: 1.18, valign: "top" } });
  s.addNotes("Appendix A2. Not presented.");
}

/* ================================================================ A3 */
{
  const s = newSlide("CONTENT", "APPENDIX A3", "Accuracy, class by class",
    "Exact box taken from the expert's outline. 3,349 lesions: 2,032 OPMD, 1,186 normal variation, 131 cancer.");
  const cats = ["SAM, all lesions", "MedSAM, all lesions", "SAM, cancers", "MedSAM, cancers"];
  s.addChart(pres.ChartType.bar, [
    { name: "Wrong (Dice below 0.5)", labels: cats, values: [13.8, 3.3, 8.4, 0.8] },
    { name: "Partly right (0.5 to 0.8)", labels: cats, values: [41.8, 41.2, 25.2, 20.6] },
    { name: "Good (Dice 0.8 or more)", labels: cats, values: [44.4, 55.5, 66.4, 78.6] },
  ], Object.assign({}, axisOpts, {
    x: MX, y: BODY_Y, w: 7.6, h: 4.3, barDir: "bar", barGrouping: "stacked",
    barGapWidthPct: 48, chartColors: [C.accent4, STONE, "292524"], showValue: false,
    showLegend: true, legendPos: "b", legendColor: C.accent3, legendFontSize: 10.5,
    legendFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 100,
    valAxisLabelFormatCode: '0"%"', valAxisMajorUnit: 25,
  }));
  txt(s, { text: "Mean Dice with the exact box", opt: { x: MX + 8.0, y: BODY_Y,
    w: CW - 8.0, h: 0.3, fontSize: 12.5, color: C.dk2 } });
  const rows = [
    [tblHead("CLASS"), tblHead("n"), tblHead("SAM"), tblHead("MedSAM")],
    [tblCell("Cancer"), tblCell("131"), tblCell("0.803"), tblCell("0.860", { bold: true })],
    [tblCell("Normal variation"), tblCell("1,186"), tblCell("0.717"), tblCell("0.792", { bold: true })],
    [tblCell("OPMD"), tblCell("2,032"), tblCell("0.705"), tblCell("0.788", { bold: true })],
    [tblCell("All lesions", { bold: true }), tblCell("3,349", { bold: true }),
      tblCell("0.713", { bold: true }), tblCell("0.792", { bold: true })],
  ];
  s.addTable(rows, { x: MX + 8.0, y: BODY_Y + 0.42, w: CW - 8.0,
    colW: [1.52, 0.68, 0.87, 1.02],
    border: { type: "solid", color: RULE, pt: 1 }, fill: { color: "FFFFFF" },
    autoPage: false });
  s.addNotes("Appendix A3. Not presented.");
}

/* ================================================================ A4 */
{
  const s = newSlide("CONTENT", "APPENDIX A4", "What reviewing the top 20% finds",
    "Masks sorted from most to least uncertain, then read in that order. The grey dashed diagonal is what a random review order would find; the dotted blue line is SAM's own confidence. Box moved by 10%, 3,349 lesions per model.");
  s.addImage({ path: path.join(ASSETS, "triage_curves.png"),
    x: MX + (CW - 9.9) / 2, y: BODY_Y + 0.04, w: 9.9, h: 9.9 / 2.5,
    objectName: "share of bad masks found against share of masks reviewed" });
  const ty = 5.78;
  rule(s, MX, ty - 0.16, CW);
  txt(s, { text: "At Dice 0.5, reviewing the most uncertain fifth finds 61% of SAM's bad masks with SAM's own confidence and 62% of MedSAM's with our box-shaking score, against 20% for a random fifth. For MedSAM our score is the only one that works: its own confidence finds 39%.",
    opt: { x: MX, y: ty, w: CW, h: 0.8, fontSize: 12.5, color: C.dk2,
      lineSpacingMultiple: 1.16, valign: "top" } });
  s.addNotes("Appendix A4. Not presented.");
}

/* ================================================================ A5 */
{
  const s = newSlide("CONTENT", "APPENDIX A5", "Which uncertainty score, at both thresholds",
    "Box moved by 10%. SAM and MedSAM are analysed separately: each has its own confidence scale. At the stricter 0.8 threshold more than half of all masks count as bad, so every score drops and the triage gain shrinks to roughly 28-33%.");
  s.addImage({ path: path.join(ASSETS, "auroc_bars.png"),
    x: MX + (CW - 9.9) / 2, y: BODY_Y + 0.04, w: 9.9, h: 9.9 / 2.5,
    objectName: "AUROC of four uncertainty scores for both models at two thresholds" });
  const ty = 5.78;
  rule(s, MX, ty - 0.16, CW);
  txt(s, { text: "At Dice 0.5: SAM's own confidence scores 0.834 and our box-shaking score 0.750. MedSAM's own confidence scores 0.619 and ours 0.759. Reviewing the most uncertain fifth finds 61% of SAM's bad masks using its own confidence, and 62% of MedSAM's using ours.",
    opt: { x: MX, y: ty, w: CW, h: 0.8, fontSize: 12.5, color: C.dk2,
      lineSpacingMultiple: 1.16, valign: "top" } });
  s.addNotes("Appendix A5. Not presented.");
}

/* ================================================================ A6 */
{
  const s = newSlide("CONTENT", "APPENDIX A6", "References and checkpoint provenance",
    "Checkpoint revisions are the commit hashes pinned at download time, so the exact weights used here can be retrieved.");
  const rows = [
    [tblHead("MODEL"), tblHead("PAPER"), tblHead("HUGGING FACE REVISION")],
    [tblCell("SAM", { bold: true }),
      tblCell("Kirillov et al., Segment Anything, ICCV 2023, pp. 4015\u20134026. arXiv:2304.02643"),
      tblCell("facebook/sam-vit-base\n70c1a07f894ebb5b307fd9eaaee97b9dfc16068f", { fontSize: 10.5 })],
    [tblCell("MedSAM", { bold: true }),
      tblCell("Ma, He, Li, Han, You, Wang, Segment anything in medical images, Nature Communications 15, 654 (2024). doi:10.1038/s41467-024-44824-z"),
      tblCell("flaviagiammarino/medsam-vit-base\na3cb4c518fc3ae8beaf1af0cd3a43867cfa28335", { fontSize: 10.5 })],
  ];
  s.addTable(rows, { x: MX, y: BODY_Y, w: CW, colW: [1.5, 5.6, CW - 7.1],
    border: { type: "solid", color: RULE, pt: 1 }, fill: { color: "FFFFFF" },
    autoPage: false });
  panel(s, MX, 4.30, CW, 1.78, C.lt2);
  txt(s, { text: "Dataset   Oral cavity photographs and expert annotations, University of Peradeniya, Sri Lanka. 3,000 photographs from 714 patients; 3,358 lesion polygons, of which 3,349 are evaluated here, from 622 patients.\n\nNote   We cite the Nature Communications paper, not the April 2023 preprint, because the checkpoint we use matches the published training procedure \u2014 see A1. The preprint describes the frozen-encoder version, which is the wanglab checkpoint.",
    opt: { x: MX + 0.34, y: 4.46, w: CW - 0.68, h: 1.52, fontSize: 12.5, color: C.dk2,
      lineSpacingMultiple: 1.18, valign: "top" } });
  s.addNotes("Appendix A6. Not presented.");
}

/* ================================================================ A7 */
{
  const s = newSlide("CONTENT", "APPENDIX A7", "How the decoder was trained, and what it cost",
    "scripts/finetune_decoder.py. AdamW, learning rate 1e-4 with cosine decay, batch 4, 12 epochs, Dice + binary cross-entropy on the decoder\u2019s native 256\u00d7256 logits. The epoch is chosen on the held-out patients, never on the test split.");
  const rows = [
    [tblHead("CLASS"), tblHead("n"), tblHead("SAM ZERO-SHOT"), tblHead("SAM TRAINED"),
      tblHead("MEDSAM ZERO-SHOT"), tblHead("MEDSAM TRAINED")],
    [tblCell("cancer"), tblCell("51"), tblCell("0.8462"), tblCell("0.8897", { bold: true }),
      tblCell("0.8597"), tblCell("0.8859", { bold: true })],
    [tblCell("normal variation"), tblCell("365"), tblCell("0.7145"), tblCell("0.8469", { bold: true }),
      tblCell("0.7936"), tblCell("0.8417", { bold: true })],
    [tblCell("OPMD"), tblCell("603"), tblCell("0.6941"), tblCell("0.8459", { bold: true }),
      tblCell("0.7829"), tblCell("0.8378", { bold: true })],
    [tblCell("all", { bold: true }), tblCell("1,019", { bold: true }),
      tblCell("0.7090", { bold: true }), tblCell("0.8485", { bold: true }),
      tblCell("0.7906", { bold: true }), tblCell("0.8416", { bold: true })],
  ];
  s.addTable(rows, { x: MX, y: BODY_Y, w: CW, colW: [2.6, 0.9, 2.0, 1.9, 2.3, 2.393],
    rowH: 0.42, border: { type: "solid", color: RULE, pt: 1 },
    fill: { color: "FFFFFF" }, autoPage: false });

  const half = (CW - 0.4) / 2;
  panel(s, MX, 4.50, half, 1.72, "FFFFFF");
  txt(s, { text: "What trains   Image encoder 89,670,912 parameters, frozen and read from the embedding cache \u2014 it never runs during training. Prompt encoder 6,220, frozen. Mask decoder 4,058,340, trained. That is why this fits on one 8 GB laptop GPU in about twelve minutes per model.",
    opt: { x: MX + 0.3, y: 4.66, w: half - 0.6, h: 1.4, fontSize: 12, color: C.dk2,
      lineSpacingMultiple: 1.16, valign: "top" } });

  panel(s, MX + half + 0.4, 4.50, half, 1.72, C.lt2);
  txt(s, { text: "It overfits early   Training loss falls from 0.24 to 0.12 across twelve epochs while held-out Dice stops moving after the first. SAM\u2019s best epoch is 10, MedSAM\u2019s is 2 \u2014 MedSAM starts closer, so it saturates sooner. 2,140 lesions to train on, 190 on 44 held-out patients to choose the epoch.",
    opt: { x: MX + half + 0.7, y: 4.66, w: half - 0.6, h: 1.4, fontSize: 12, color: C.dk2,
      lineSpacingMultiple: 1.16, valign: "top" } });
  s.addNotes("Appendix A7. Not presented.\nIf asked whether the test split leaked: the split is Student 1's, by patient. No patient appears in both halves, the validation patients are carved out of the training half, and the test split is read exactly once, after the epoch has been chosen.\nIf asked why not more epochs: held-out Dice is flat after epoch 1 while training loss keeps falling. More epochs would memorise, not generalise.");
}

/* ================================================================ A8 */
{
  const s = newSlide("CONTENT", "APPENDIX A8", "Boundary accuracy, which Dice cannot see",
    "scripts/boundary_run.py, zero-shot box prompt, the 1,019 test lesions, work frame. HD95 is the 95th percentile of the distance between the two boundaries, in pixels at longest side 1024. NSD is the fraction of boundary within 1% of the image diagonal, about 13 px.");
  const rows = [
    [tblHead("MODEL"), tblHead("DICE"), tblHead("IoU"), tblHead("HD95 MEAN"),
      tblHead("HD95 MEDIAN"), tblHead("NSD")],
    [tblCell("SAM", { bold: true }), tblCell("0.7090"), tblCell("0.5896"),
      tblCell("49.0 px"), tblCell("36.1 px"), tblCell("0.6848")],
    [tblCell("MedSAM", { bold: true }), tblCell("0.7906"), tblCell("0.6699"),
      tblCell("41.3 px"), tblCell("28.3 px"), tblCell("0.7172")],
  ];
  s.addTable(rows, { x: MX, y: BODY_Y, w: CW, colW: [2.4, 1.9, 1.9, 2.0, 2.1, CW - 10.3],
    rowH: 0.46, border: { type: "solid", color: RULE, pt: 1 },
    fill: { color: "FFFFFF" }, autoPage: false });

  const half = (CW - 0.4) / 2;
  panel(s, MX, 3.46, half, 1.86, C.lt2);
  txt(s, { text: "Why it matters   Take only the lesions scoring between 0.78 and 0.82 Dice \u2014 by overlap, the same mask. Their HD95 runs from 4 px to 217 px for SAM, median 29. Dice is blind to the difference between a boundary that tracks the edge and one that bulges a centimetre past it, and the second is the one an annotator has to redraw.",
    opt: { x: MX + 0.3, y: 3.62, w: half - 0.6, h: 1.54, fontSize: 12, color: C.dk2,
      lineSpacingMultiple: 1.16, valign: "top" } });

  panel(s, MX + half + 0.4, 3.46, half, 1.86, "FFFFFF");
  txt(s, { text: "The ordering holds   MedSAM is ahead on both boundary metrics, not only on overlap, so the zero-shot gap is not an artefact of the measure. NSD by class puts OPMD last for both \u2014 SAM 0.634, MedSAM 0.669 \u2014 which is the same class the trained decoder gains most on.",
    opt: { x: MX + half + 0.7, y: 3.62, w: half - 0.6, h: 1.54, fontSize: 12, color: C.dk2,
      lineSpacingMultiple: 1.16, valign: "top" } });

  panel(s, MX, 5.52, CW, 0.82, "FFFFFF");
  txt(s, { text: [
    { text: "Two of SAM\u2019s 1,019 masks are empty. ", options: { bold: true, color: C.accent4 } },
    { text: "R-26-03__221 and R-66-01__581, both OPMD: given a box, SAM returns nothing at all. HD95 is undefined there and those two rows are excluded from its mean.",
      options: { color: C.dk1 } },
  ], opt: { x: MX + 0.34, y: 5.52, w: CW - 0.68, h: 0.82, fontSize: 13,
    valign: "middle", lineSpacingMultiple: 1.14 } });
  s.addNotes("Appendix A8. Not presented.\nThe project abstract promises Dice and boundary-based metrics. These are the boundary ones, on the primary condition: the annotation file's own box, no jitter, the held-out test split.\nThe argument for having them: Dice saturates. Two masks at 0.80 can be a clean edge or a mask bulging well past the lesion, and HD95 separates them - 4 px to 217 px inside a four-hundredth of Dice.\nMedSAM leads on both, so the zero-shot ordering is not an artefact of choosing overlap as the measure.");
}

/* -------------------------------------------------------------------- go */
(async () => {
  await pres.writeFile({ fileName: OUT });
  if (applyTheme) await applyTheme(OUT, T);
  console.log("wrote", OUT);
})();
