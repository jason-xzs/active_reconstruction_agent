/** Offline export of authored colour regions at their SCAD positions, without GT. */
import { readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { createHash } from "node:crypto";
import { splitScadByColor } from "../../upstream/Procedura/src/render/color_split.ts";
import { writePaintedOBJ } from "../../upstream/Procedura/src/mesh/obj-mtl.ts";

const output = resolve(process.argv[2]!);
const source = readFileSync(join(output, "final_painted.scad"), "utf8");
const colours = await splitScadByColor(source, join(output, "metric_paint_build"));
if (!colours.length) throw new Error("No authored colour regions compiled; no metric material export");
const materials: Record<string, number[]>[] = [];
let current: Record<string, number[]> | undefined;
for (const line of readFileSync(join(output, "final_painted.mtl"), "utf8").split("\n")) {
  const [tag, ...values] = line.trim().split(/\s+/);
  if (tag === "newmtl") { current = {}; materials.push(current); }
  else if (current && ["Kd", "Pr", "Pm", "Ke"].includes(tag!)) current[tag!] = values.map(Number);
}
let unmatched = 0;
const parts = colours.map((part, index) => {
  const ranked = materials.filter(m => m.Kd?.length === 3).map(m => ({ m,
    distance: Math.hypot(...m.Kd!.map((value, i) => value - part.color[i]!)) })).sort((a, b) => a.distance - b.distance);
  const closest = ranked[0];
  const m = closest && closest.distance < .02 ? closest.m : undefined;
  if (!m) unmatched++;
  return { name: `colour_${index}`, stlPath: part.stl, color: part.color,
    roughness: m?.Pr?.[0] ?? .5, metalness: m?.Pm?.[0] ?? 0 };
});
const result = writePaintedOBJ({ parts, objOut: join(output, "mesh.obj"), mtlOut: join(output, "mesh.mtl") });
// Invert the EXACT normalization returned for these freshly compiled parts.
// No shape fitting, reference dimensions or assumption about final.obj's bbox.
const lines = readFileSync(result.objPath, "utf8").split("\n").map(line => {
  if (!line.startsWith("v ")) return line;
  const xyz = line.trim().split(/\s+/).slice(1).map(Number);
  return "v " + xyz.map((value, axis) => ((value / result.scale + result.center[axis]!) * .001).toPrecision(12)).join(" ");
});
writeFileSync(result.objPath, lines.join("\n"));
writeFileSync(join(output, "metric_paint_conversion.json"), JSON.stringify({
  source: "final_painted.scad", source_sha256: createHash("sha256").update(source).digest("hex"),
  authored_units: "millimetres", output_units: "metres", parts: result.partsWritten,
  inverse_normalization: { scale: result.scale, center_mm: result.center },
  gt_alignment_or_scale_fit: false, unmatched_pbr_colours: unmatched,
  appearance: "Authored SCAD colour regions; PBR properties matched to published MTL within RGB distance 0.02. Unmatched regions use roughness 0.5, metalness 0. No GT colours transferred.",
}, null, 2));
console.log(`[metric-paint] ${result.partsWritten} colour regions exported in metres`);
