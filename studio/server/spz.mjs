import { readFileSync, writeFileSync } from "node:fs";
import { transcodeSpz, SplatFileType } from "@sparkjsdev/spark";

const { fileBytes } = await transcodeSpz({
  inputs: [{ fileBytes: readFileSync(0), fileType: SplatFileType.SPLAT }],
  maxSh: 0,
  fractionalBits: Number(process.argv[2] ?? 12),
  version: 2,
});
writeFileSync(1, fileBytes);
