import { createHash, randomUUID } from "node:crypto";
import {
  mkdir,
  open,
  readFile,
  rename,
  stat,
  writeFile,
} from "node:fs/promises";
import path from "node:path";

export function canonicalise(value) {
  if (Array.isArray(value)) return value.map(canonicalise);
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.keys(value)
        .sort()
        .map((key) => [key, canonicalise(value[key])]),
    );
  }
  if (typeof value === "number" && !Number.isFinite(value)) {
    throw new Error("Canonical JSON refuses NaN and infinite values");
  }
  if (value === undefined) {
    throw new Error("Canonical JSON refuses undefined values");
  }
  return value;
}

export function canonicalJson(value) {
  return `${JSON.stringify(canonicalise(value), null, 2)}\n`;
}

export function sha256Text(text) {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

export function sha256Canonical(value) {
  return sha256Text(canonicalJson(value));
}

export async function sha256File(filePath) {
  const handle = await open(filePath, "r");
  const hash = createHash("sha256");
  try {
    for await (const chunk of handle.readableWebStream({ type: "bytes" })) {
      hash.update(chunk);
    }
  } finally {
    await handle.close();
  }
  return hash.digest("hex");
}

export function resolveInside(root, ...parts) {
  const absoluteRoot = path.resolve(root);
  const candidate = path.resolve(absoluteRoot, ...parts);
  const relative = path.relative(absoluteRoot, candidate);
  if (
    relative === ".."
    || relative.startsWith(`..${path.sep}`)
    || path.isAbsolute(relative)
  ) {
    throw new Error(`Path escapes experiment root: ${candidate}`);
  }
  return candidate;
}

export async function atomicWriteText(filePath, content) {
  await mkdir(path.dirname(filePath), { recursive: true });
  const temporary = `${filePath}.tmp.${randomUUID()}`;
  await writeFile(temporary, content, { encoding: "utf8", flag: "w" });
  await rename(temporary, filePath);
}

export async function atomicWriteJson(filePath, value) {
  await atomicWriteText(filePath, canonicalJson(value));
}

export async function readJson(filePath) {
  return JSON.parse(await readFile(filePath, "utf8"));
}

export async function pathExists(filePath) {
  try {
    await stat(filePath);
    return true;
  } catch (error) {
    if (error?.code === "ENOENT") return false;
    throw error;
  }
}

export function csvEscape(value) {
  if (value === undefined || value === null) return "";
  const text = String(value);
  if (/[",\r\n]/.test(text)) return `"${text.replaceAll('"', '""')}"`;
  return text;
}

export function encodeCsv(columns, rows = []) {
  const lines = [columns.map(csvEscape).join(",")];
  for (const row of rows) {
    lines.push(columns.map((column) => csvEscape(row[column])).join(","));
  }
  return `${lines.join("\n")}\n`;
}

export function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (quoted) {
      if (character === '"' && text[index + 1] === '"') {
        cell += '"';
        index += 1;
      } else if (character === '"') {
        quoted = false;
      } else {
        cell += character;
      }
    } else if (character === '"') {
      if (cell.length !== 0) throw new Error("Malformed CSV quote");
      quoted = true;
    } else if (character === ",") {
      row.push(cell);
      cell = "";
    } else if (character === "\n") {
      row.push(cell.replace(/\r$/, ""));
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += character;
    }
  }
  if (quoted) throw new Error("Unterminated CSV quote");
  if (cell.length > 0 || row.length > 0) {
    row.push(cell.replace(/\r$/, ""));
    rows.push(row);
  }
  if (rows.length === 0) return { columns: [], rows: [] };
  const columns = rows[0];
  if (new Set(columns).size !== columns.length) throw new Error("Duplicate CSV column");
  const objects = rows.slice(1)
    .filter((cells) => !(cells.length === 1 && cells[0] === ""))
    .map((cells, rowIndex) => {
      if (cells.length !== columns.length) {
        throw new Error(`CSV row ${rowIndex + 2} has ${cells.length} fields; expected ${columns.length}`);
      }
      return Object.fromEntries(columns.map((column, index) => [column, cells[index]]));
    });
  return { columns, rows: objects };
}
