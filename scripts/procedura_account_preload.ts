/** Saved Codex login adapter. No HTTP model request or credential forwarding. */
import { appendFileSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { toChatSSE } from "./procedura_responses_preload";
type Wire = Record<string, any>;

export function readSensorContent(contextPath?: string): Wire[] {
  if (!contextPath) return [];
  const context = JSON.parse(readFileSync(contextPath, "utf8"));
  const content: Wire[] = [{type: "text", text: context.instruction}];
  for (const view of context.views) {
    content.push({type: "text", text: `Acquired RGB view ${view.id}: masked foreground, then original camera context. White masked pixels are unknown/occluded, NOT holes or white material.`});
    for (const file of new Set([view.image, view.raw_context].filter(Boolean))) {
      content.push({type: "image_url", image_url: {url: "data:image/png;base64," +
        readFileSync(resolve(dirname(contextPath), file as string)).toString("base64")}});
    }
  }
  return content;
}

export function accountCall(chat: Wire, folder: string, signal: AbortSignal): Promise<Wire> {
  const python = process.env.PROCEDURA_ACCOUNT_PYTHON;
  if (!python) throw new Error("Missing account Python executor");
  return new Promise((resolveResult, reject) => {
    if (signal.aborted) { reject(signal.reason); return; }
    const child = spawn(python, ["-m", "policy.procedura_account", "--folder", folder], {
      detached: true, stdio: ["pipe", "pipe", "pipe"], env: process.env,
    });
    let output = "", errors = "";
    const abort = () => { if (child.pid) { try { process.kill(-child.pid, "SIGTERM"); } catch {} } };
    signal.addEventListener("abort", abort, {once: true});
    child.stdout.on("data", chunk => { output += chunk; });
    child.stderr.on("data", chunk => { errors = (errors + chunk).slice(-4000); });
    child.on("error", error => { signal.removeEventListener("abort", abort); reject(error); });
    child.on("close", code => {
      signal.removeEventListener("abort", abort);
      if (signal.aborted) { reject(signal.reason); return; }
      if (code !== 0) { reject(new Error(`Account executor exited ${code}; evidence: ${folder}; ${errors}`)); return; }
      try { resolveResult(JSON.parse(output)); } catch { reject(new Error("Invalid account executor response")); }
    });
    child.stdin.on("error", () => {});
    child.stdin.end(JSON.stringify(chat));
  });
}

export function installAccountAdapter(base: string, output: string, sensor: Wire[] = [], runner = accountCall) {
  const nativeFetch = globalThis.fetch;
  const endpoint = base.replace(/\/$/, "") + "/chat/completions";
  const adapted = async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
    const url = input instanceof Request ? input.url : String(input);
    // This preload is confined to a baseline process. Fail closed if any model
    // request bypasses the selected account route, including image generation.
    if (url !== endpoint) throw new Error("Account Procedura forbids HTTP model fallback: " + new URL(url).pathname);
    const request = new Request(input, init);
    const chat = await request.json() as Wire;
    if (sensor.length) chat.messages.push({role: "user", content: sensor});
    const folder = resolve(output, "account_calls", randomUUID());
    const event: Wire = {folder, model: chat.model, authentication: "chatgpt", API_key_used: false};
    try {
      const response = await runner(chat, folder, request.signal);
      const stream = toChatSSE(response);
      event.status = "completed"; event.usage = response.usage;
      return new Response(stream, {headers: {"content-type": "text/event-stream"}});
    } catch (error) {
      event.status = "failed"; event.error_type = (error as Error).name;
      if (request.signal.aborted) throw request.signal.reason;
      // Non-retryable transport error: no hidden paid repeat or API fallback.
      return new Response(JSON.stringify({error: {message: `Account decision failed; see ${folder}`}}),
        {status: 400, headers: {"content-type": "application/json"}});
    } finally { appendFileSync(resolve(output, "procedura_account.jsonl"), JSON.stringify(event) + "\n"); }
  };
  globalThis.fetch = Object.assign(adapted, {preconnect: nativeFetch.preconnect}) as typeof fetch;
  return () => {globalThis.fetch = nativeFetch;};
}

if (process.env.PROCEDURA_OPENAI_API_STYLE === "account") {
  if (!process.env.OPENAI_BASE_URL || !process.env.PROCEDURA_ACCOUNT_OUTPUT)
    throw new Error("Missing Procedura account route/output");
  installAccountAdapter(process.env.OPENAI_BASE_URL, process.env.PROCEDURA_ACCOUNT_OUTPUT,
    readSensorContent(process.env.PROCEDURA_SENSOR_CONTEXT));
}
