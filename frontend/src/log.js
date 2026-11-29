import { api } from "./data";

const friendly = {
  pack_soc: "State of charge",
  bms_range: "Estimated range",
  module_temp: "Module temperature",
  ambient_temp: "Outside temperature",
  cell_voltage: "Cell voltage",
};
export function labelFor(channel) {
  const name = friendly[channel.name] || channel.name.replaceAll("_", " ");
  return [
    name[0].toUpperCase() + name.slice(1),
    channel.module && "M" + channel.module,
    channel.cell && "cell " + channel.cell,
    channel.sensor,
  ]
    .filter(Boolean)
    .join(" · ");
}
export function sampleDay(time) {
  return typeof time === "string" ? time.slice(0, 10) : "";
}
export function millis(time) {
  return typeof time === "number" ? time * 1000 : Date.parse(time);
}
export function timeLabel(t) {
  return typeof t === "number"
    ? t + " s"
    : t?.replace("T", " ").slice(0, 19) || "—";
}

export async function openLog(file) {
  if (!/\.json$/i.test(file.name))
    throw Error("Choose a .json measurement log.");
  if (file.size > 200 * 1024 * 1024)
    throw Error("Choose a file smaller than 200 MB.");
  const log = await api("logs", { method: "POST", body: file });
  return { ...log, name: file.name };
}
