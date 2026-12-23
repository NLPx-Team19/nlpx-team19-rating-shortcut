// Runs both models on the visitor's device. Text goes in, two numbers come out; nothing is sent anywhere.
import * as ort from "./ort/ort.wasm.min.mjs";
import { makeTokenizer } from "./tokenizer.js";

ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
const models = {};
let encode;

async function load({ id, bytes }) {
  encode ??= makeTokenizer(await (await fetch(new URL("./tokenizer.json", import.meta.url))).json());
  await models[id]?.release();
  delete models[id];
  const model = await ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: ["wasm"] }).catch(error => {
    console.warn(error);
    throw new Error("A model could not start. Either the file is the wrong kind, or this device has too little free memory (about 2.5 GB is needed).");
  });
  if (model.inputNames.join() !== "ids" || model.outputNames.join() !== "positive") {
    await model.release();
    throw new Error("This file is not a model for this page.");
  }
  models[id] = model;
}

async function ask({ text }) {
  const ids = encode(text), answer = {};
  const input = new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
  for (const id of ["A", "B"]) answer[id] = (await models[id].run({ ids: input })).positive.data[0];
  return answer;
}

let last = Promise.resolve(); // one job at a time
onmessage = ({ data }) => {
  last = last.then(() => (data.bytes ? load(data) : ask(data)))
    .then(value => postMessage({ job: data.job, value }), error => postMessage({ job: data.job, error: String(error?.message ?? error) }));
};
