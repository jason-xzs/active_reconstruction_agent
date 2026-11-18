/** Local wire adapter for the unmodified Procedura CLI on Responses-only endpoints.
 * The official harness still owns prompts, history, tools, gates and retries.
 * A response is released to it only after the complete Responses event arrives.
 */
import { appendFileSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { spawnSync } from "node:child_process";

type Wire = Record<string, any>;
export const reasoningByCall = new Map<string, Wire[]>();

export function toResponses(chat: Wire): Wire {
  const input: Wire[] = [];
  const replayed = new Set<string>();
  for (const message of chat.messages ?? []) {
    if (message.role === "tool") {
      input.push({ type: "function_call_output", call_id: message.tool_call_id,
        output: typeof message.content === "string" ? message.content : JSON.stringify(message.content) });
      continue;
    }
    const parts = typeof message.content === "string"
      ? [{ type: "text", text: message.content }] : message.content ?? [];
    const content = parts.map((part: Wire) => {
      if (part.type === "text") return { type: message.role === "assistant" ? "output_text" : "input_text", text: part.text };
      if (part.type === "image_url") return { type: "input_image", image_url: part.image_url.url,
        ...(part.image_url.detail ? { detail: part.image_url.detail } : {}) };
      throw new Error("Unsupported chat content in Procedura Responses adapter");
    }).filter((part: Wire) => part.type === "input_image" || part.text);
    if (content.length) input.push({ role: message.role, content });
    for (const call of message.tool_calls ?? []) {
      for (const item of reasoningByCall.get(call.id) ?? []) {
        if (!replayed.has(item.id)) { input.push(item); replayed.add(item.id); }
      }
      input.push({ type: "function_call", call_id: call.id,
        name: call.function.name, arguments: call.function.arguments });
    }
  }
  const body: Wire = { model: chat.model, input, store: false, stream: true,
    reasoning: { effort: chat.reasoning_effort ?? "high" }, include: ["reasoning.encrypted_content"] };
  if (chat.max_completion_tokens ?? chat.max_tokens) body.max_output_tokens = chat.max_completion_tokens ?? chat.max_tokens;
  if (chat.tools?.length) {
    body.tools = chat.tools.map((tool: Wire) => {
      if (tool.type !== "function") throw new Error("Unsupported tool in Procedura Responses adapter");
      return { type: "function", ...tool.function, strict: tool.function.strict ?? false };
    });
    body.parallel_tool_calls = chat.parallel_tool_calls ?? false;
  }
  if (chat.tool_choice) body.tool_choice = typeof chat.tool_choice === "string" ? chat.tool_choice
    : { type: "function", name: chat.tool_choice.function.name };
  if (chat.response_format) {
    const f = chat.response_format;
    body.text = { format: f.type === "json_schema" ? { type: "json_schema", ...f.json_schema } : f };
  }
  // Sampling temperature/top_p are not supported by this reasoning configuration.
  return body;
}

export function terminalResponse(raw: string): Wire {
  // Some compatible services return JSON even with stream=true.
  try {
    const parsed = JSON.parse(raw);
    if (parsed.object === "response" || Array.isArray(parsed.output)) return parsed;
    if (typeof parsed.output_text === "string" && /^(event:|data:)/.test(parsed.output_text.trimStart())) {
      return terminalResponse(parsed.output_text);
    }
  } catch { /* Parse the SSE terminal event below. */ }
  let terminal: Wire | undefined;
  for (const frame of raw.replaceAll("\r\n", "\n").split("\n\n")) {
    const data = frame.split("\n").filter(line => line.startsWith("data:"))
      .map(line => line.slice(5).trimStart()).join("\n");
    if (!data || data === "[DONE]") continue;
    let event: Wire;
    try { event = JSON.parse(data); } catch { throw new Error("Malformed Responses SSE event"); }
    if (["response.completed", "response.incomplete", "response.failed"].includes(event.type)) terminal = event.response;
    // The following response.failed event carries structured error + Retry-After.
  }
  if (!terminal) throw new Error("Responses stream ended without a terminal response");
  return terminal;
}

export function toChatSSE(response: Wire): string {
  const output: Wire[] = response.output ?? [];
  const calls = output.filter(item => item.type === "function_call");
  const incomplete = response.status === "incomplete" && response.incomplete_details?.reason === "max_output_tokens";
  if (response.status !== "completed" && !(incomplete && !calls.length)) {
    throw new Error("Responses result is not complete; refusing to execute partial tools");
  }
  const reasoning = output.filter(item => item.type === "reasoning");
  for (const call of calls) reasoningByCall.set(call.call_id, reasoning);
  const content = output.filter(item => item.type === "message")
    .flatMap(item => item.content ?? []).filter(part => part.type === "output_text")
    .map(part => part.text).join("");
  if (!content && !calls.length) throw new Error("Responses result has no text or tool call");
  const delta: Wire = { role: "assistant", ...(content ? { content } : {}) };
  if (calls.length) delta.tool_calls = calls.map((call, index) => ({ index, id: call.call_id,
    type: "function", function: { name: call.name, arguments: call.arguments } }));
  const chunk = { id: response.id, object: "chat.completion.chunk", model: response.model,
    choices: [{ index: 0, delta, finish_reason: incomplete ? "length" : calls.length ? "tool_calls" : "stop" }],
    usage: { prompt_tokens: response.usage?.input_tokens ?? 0, completion_tokens: response.usage?.output_tokens ?? 0,
      total_tokens: response.usage?.total_tokens ?? 0 } };
  return `data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`;
}

export type BudgetBridge = { python: string; output: string };
function budgetCall(config: BudgetBridge, operation: string, value: Wire): Wire {
  const result = spawnSync(config.python, ["-m", "runtime.request_budget", operation, "--output", config.output], {
    input: JSON.stringify(value), encoding: "utf8", maxBuffer: 64 * 1024 * 1024,
    env: { ...process.env, PYTHONPATH: resolve(import.meta.dir, "../src") + ":" + (process.env.PYTHONPATH ?? "") },
  });
  let reply: Wire;
  try { reply = JSON.parse(result.stdout); } catch { throw new Error("Local paid-request budget bridge unavailable"); }
  if (result.status !== 0 && reply.ok !== false) throw new Error("Local budget bridge did not complete");
  return reply;
}

export function installAdapter(baseURL: string, auditPath?: string, sensorContent: Wire[] = [], budget?: BudgetBridge) {
  const nativeFetch = globalThis.fetch;
  const base = baseURL.replace(/\/$/, "");
  let call = 0;
  const adapted = async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]): Promise<Response> => {
    const url = input instanceof Request ? input.url : String(input);
    if (url !== base + "/chat/completions") return nativeFetch(input, init);
    const request = new Request(input, init);
    const chat = await request.json() as Wire;
    let body = toResponses(chat);
    if (sensorContent.length) body.input.push({ role: "user", content: sensorContent });
    const start = performance.now();
    const event: Wire = { call: ++call, model: body.model, reasoning_effort: body.reasoning.effort,
      route: "responses", image_count: body.input.flatMap((item: Wire) => item.content ?? [])
        .filter((part: Wire) => part.type === "input_image").length };
    let reservation: number | undefined;
    let received = false;
    let usage: Wire | undefined;
    let waitingForNetwork = false;
    try {
      if (budget) {
        const reply = budgetCall(budget, "reserve", body);
        if (!reply.ok) {
          event.status = "budget_blocked"; event.stop_reason = reply.reason;
          return new Response(JSON.stringify({ error: { message: reply.reason } }), {
            status: 402, headers: { "content-type": "application/json" } });
        }
        reservation = reply.index; body = reply.body;
        event.budget_ledger = reply.ledger; event.budget_reservation = reservation;
      }
      const headers = new Headers(request.headers);
      headers.delete("content-length");
      headers.set("content-type", "application/json");
      waitingForNetwork = true;
      const response = await nativeFetch(base + "/responses", { method: "POST", headers,
        body: JSON.stringify(body), signal: request.signal, timeout: false } as RequestInit);
      waitingForNetwork = false;
      event.http_status = response.status;
      if (!response.ok) {
        // Do not forward provider error bodies that might echo credentials.
        await response.body?.cancel();
        event.status = "http_error";
        return new Response(JSON.stringify({ error: { message: `Responses endpoint HTTP ${response.status}` } }),
          { status: response.status, headers: { "content-type": "application/json" } });
      }
      const payload = terminalResponse(await response.text());
      received = true; usage = payload.usage;
      event.response_model = payload.model; event.response_id = payload.id; event.usage = payload.usage;
      if (payload.status === "failed" && payload.error) {
        const error = payload.error;
        event.service_error_code = /^[a-zA-Z0-9_]{1,80}$/.test(error.code ?? "") ? error.code : "unspecified";
        const retryable = ["server_is_overloaded", "server_error", "rate_limit_exceeded"].includes(error.code)
          || ["service_unavailable_error", "server_error", "rate_limit_error"].includes(error.type);
        const retryHeaders = error.headers ?? {};
        const delay = retryHeaders["retry-after-ms"] !== undefined ? Number(retryHeaders["retry-after-ms"]) / 1000 : Number(retryHeaders["retry-after"] ?? 0);
        event.retry_after_s = Number.isFinite(delay) ? delay : null;
        event.status = "service_failed";
        if (retryable && Number.isFinite(delay) && delay > 0) {
          // Upstream's fetch retry ignores Retry-After. Hold THIS request until
          // the requested cooldown expires; its existing abort budget still applies.
          console.log(`[responses] service overloaded; waiting ${delay}s before upstream retry`);
          await new Promise<void>((resolve, reject) => {
            if (request.signal.aborted) { reject(request.signal.reason); return; }
            const abort = () => { clearTimeout(timer); reject(request.signal.reason); };
            const timer = setTimeout(() => { request.signal.removeEventListener("abort", abort); resolve(); }, delay * 1000);
            request.signal.addEventListener("abort", abort, { once: true });
          });
        }
        return new Response(JSON.stringify({ error: { code: event.service_error_code } }),
          { status: retryable ? 503 : 400, headers: { "content-type": "application/json" } });
      }
      const stream = toChatSSE(payload);
      event.status = payload.status;
      return new Response(stream, { headers: { "content-type": "text/event-stream" } });
    } catch (error) {
      event.status = "failed"; event.error_type = (error as Error).name;
      if (request.signal.aborted) throw request.signal.reason;
      if (waitingForNetwork && (error as Error).name === "TypeError") {
        // Let the upstream's existing bounded retry policy handle a failed
        // connection. Never echo its potentially credential-bearing message.
        event.status = "network_error";
        return new Response(JSON.stringify({ error: { message: "Responses connection failed" } }),
          { status: 503, headers: { "content-type": "application/json" } });
      }
      throw new Error("Procedura Responses transport failed; see sanitized API audit");
    } finally {
      if (budget && reservation !== undefined) {
        const saved = budgetCall(budget, "complete", { index: reservation, received, usage });
        if (!saved.ok) throw new Error("Paid request usage could not be recorded; reservation remains in flight");
      }
      event.elapsed_s = (performance.now() - start) / 1000;
      if (auditPath) appendFileSync(auditPath, JSON.stringify(event) + "\n");
    }
  };
  globalThis.fetch = Object.assign(adapted, { preconnect: nativeFetch.preconnect }) as typeof fetch;
  return () => { globalThis.fetch = nativeFetch; };
}

if (process.env.PROCEDURA_OPENAI_API_STYLE === "responses") {
  if (!process.env.OPENAI_BASE_URL) throw new Error("Missing authorized Procedura endpoint");
  if (!process.env.PROCEDURA_BUDGET_PYTHON || !process.env.PROCEDURA_BUDGET_OUTPUT)
    throw new Error("Procedura API requires the shared paid-request budget bridge");
  const sensorContent: Wire[] = [];
  const contextPath = process.env.PROCEDURA_SENSOR_CONTEXT;
  if (contextPath) {
    const context = JSON.parse(readFileSync(contextPath, "utf8"));
    sensorContent.push({ type: "input_text", text: context.instruction });
    for (const view of context.views) {
      sensorContent.push({ type: "input_text", text: `Acquired RGB view ${view.id}: masked foreground, then original camera context. White masked pixels are unknown/occluded, NOT holes or white material.` });
      for (const file of new Set([view.image, view.raw_context].filter(Boolean))) sensorContent.push({ type: "input_image",
        image_url: "data:image/png;base64," + readFileSync(resolve(dirname(contextPath), file)).toString("base64") });
    }
  }
  installAdapter(process.env.OPENAI_BASE_URL, process.env.PROCEDURA_API_AUDIT, sensorContent, {
    python: process.env.PROCEDURA_BUDGET_PYTHON, output: process.env.PROCEDURA_BUDGET_OUTPUT });
}
