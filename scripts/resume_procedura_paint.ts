/** Continue official paint on existing refined geometry; never re-run draft/refine. */
import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
if (!process.env.PROCEDURA_UPSTREAM) throw new Error("Verified Procedura source path required");
const { runPaint } = await import(pathToFileURL(join(process.env.PROCEDURA_UPSTREAM, "src/pipeline/paint.ts")).href);

const output = resolve(process.argv[2]!);
const digest = () => createHash("sha256").update(readFileSync(join(output,"final.scad"))).digest("hex");
const before = digest();
const result = await runPaint({outputDir: output, stem: "final", model: process.env.PROCEDURA_MODEL,
  trajectoryPathOverride: join(output,"_trajectory/paint_resume.jsonl")});
if (digest() !== before) throw new Error("Frozen refined geometry changed during paint resume");
writeFileSync(join(output,"paint_resume_result.json"),JSON.stringify({ok: result.ok,
  final_scad_sha256: before, duration_ms: result.durationMs, part_count: result.parts.length,
  painted_obj: result.paintedObjPath, trajectory: result.trajectoryPath},null,2));
console.log(`phase 3 (paint): ${result.ok ? "ok" : "FAILED"}`);
process.exitCode = result.ok ? 0 : 3;
