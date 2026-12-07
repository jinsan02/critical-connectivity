// critical-connectivity 구조도 3장을 Excalidraw 파일(.excalidraw)로 만든다. node gen.mjs
// Tiny Lab 톤: 종이색 바탕 · 파스텔 칸 · Lucide 아이콘 · 나눔손글씨 펜(render.html 이 글꼴을 입힌다).
// 상자 안 글자는 핵심 몇 단어만, 자세한 설명은 위키로.
import { writeFileSync } from "node:fs";

const C = { violet: "#e5dbff", blue: "#d0ebff", green: "#d3f9d8", yellow: "#fff3bf", red: "#ffe3e3", gray: "#f1f3f5", white: "#ffffff" };
const DEEP = { "#e5dbff": "#6741d9", "#d0ebff": "#1971c2", "#d3f9d8": "#2f9e44", "#fff3bf": "#e67700", "#ffe3e3": "#c92a2a", "#f1f3f5": "#495057", "#ffffff": "#343a40" };
const INK = "#343a40", RED = "#e03131", MUTED = "#adb5bd", SUB = "#495057";
const S = { title: 52, sub: 30, head: 38, body: 31, label: 28, frame: 30 };
let seed = 1000;
const nid = (p) => `${p}-${++seed}`;
const base = (o) => ({ angle: 0, strokeColor: INK, backgroundColor: "transparent", fillStyle: "solid", strokeWidth: 2, strokeStyle: "solid",
  roughness: 1, opacity: 100, groupIds: [], frameId: null, roundness: null, seed: ++seed, version: 1, versionNonce: ++seed, isDeleted: false,
  boundElements: null, updated: 1, link: null, locked: false, ...o });
const cw = (ch, s) => (/[ㄱ-힝]/.test(ch) ? s * 0.8 : s * 0.45);
const tw = (line, s) => [...line].reduce((a, ch) => a + cw(ch, s), 0);

function text(x, y, t, { size = S.body, align = "center", color = INK } = {}) {
  const lines = t.split("\n");
  const width = Math.max(...lines.map((l) => tw(l, size)));
  const height = lines.length * size * 1.25;
  return base({ id: nid("t"), type: "text", x: align === "center" ? x - width / 2 : x, y, width, height, text: t, originalText: t,
    fontSize: size, fontFamily: 2, textAlign: align, verticalAlign: "top", baseline: size, containerId: null, lineHeight: 1.25,
    strokeColor: color, autoResize: true });
}

function box(x, y, w, h, head, body, { fill = C.white, dashed = false, stroke = INK, icon } = {}) {
  const r = base({ id: nid("r"), type: "rectangle", x, y, width: w, height: h, backgroundColor: fill, roundness: { type: 3 },
    strokeStyle: dashed ? "dashed" : "solid", strokeColor: stroke });
  const out = [r], ids = [];
  if (head) { const hl = text(x + w / 2, y, head, { size: S.head }); out.push(hl); ids.push(hl.id); }
  if (body) { const tt = text(x + w / 2, y, body, { size: S.body, color: SUB }); out.push(tt); ids.push(tt.id); }
  r.customData = { stack: ids, icon, iconColor: DEEP[fill] || INK };
  return out;
}

function frame(x, y, w, h, title) {
  return [base({ id: nid("f"), type: "rectangle", x, y, width: w, height: h, strokeStyle: "dashed", strokeColor: MUTED, roughness: 0, roundness: { type: 3 } }),
    text(x + 20, y + 12, title, { size: S.frame, align: "left", color: SUB })];
}

function arrow(pts, label, { dashed = false, both = false, lx, ly } = {}) {
  const [x0, y0] = pts[0];
  const a = base({ id: nid("a"), type: "arrow", x: x0, y: y0, width: 0, height: 0, points: pts.map(([x, y]) => [x - x0, y - y0]),
    strokeStyle: dashed ? "dashed" : "solid", roundness: pts.length > 2 ? null : { type: 2 }, startBinding: null, endBinding: null,
    startArrowhead: both ? "arrow" : null, endArrowhead: "arrow", lastCommittedPoint: null, elbowed: false });
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  a.width = Math.max(...xs) - Math.min(...xs);
  a.height = Math.max(...ys) - Math.min(...ys);
  const out = [a];
  if (label) {
    const mx = lx ?? (pts[0][0] + pts[pts.length - 1][0]) / 2, my = ly ?? (pts[0][1] + pts[pts.length - 1][1]) / 2 - 22;
    const lt = text(mx, my, label, { size: S.label, color: SUB });
    lt.customData = { cx: mx, cy: my };
    out.push(lt);
  }
  return out;
}

function head(title, sub) {
  const t = text(20, 6, title, { size: S.title, align: "left" });
  t.customData = { titleIcon: true };
  return [t, text(22, 66, sub, { size: S.sub, align: "left", color: SUB })];
}

function save(name, els) {
  writeFileSync(new URL(`./${name}.excalidraw`, import.meta.url), JSON.stringify({ type: "excalidraw", version: 2, source: "critical-connectivity",
    elements: els.flat(), appState: { viewBackgroundColor: "#fffdf7", gridSize: null }, files: {} }, null, 1));
  console.log("wrote", name, els.flat().length);
}


// 1. 모델 구조 ------------------------------------------------------------------
save("01_architecture", [
  head("모델 구조: 작은 모델 8개를 잇는 Cross-Model", "블록 풀 64M (폭 288 · 8층 체인 8개), 한 입력은 Top-1 경로 하나만 지난다 · 활성 8M"),
  frame(20, 130, 1180, 700, "Cross-Model (기획서 §5.4 ~ §5.7)"),
  box(60, 200, 260, 120, "입력", "a + b mod 97", { fill: C.gray, icon: "keyboard" }),
  box(60, 420, 260, 150, "Router 0", "체인 8개 중 하나\n(Top-1)", { fill: C.violet, icon: "route" }),
  box(430, 190, 300, 110, "체인 1 · 8M", "블록 8층", { fill: C.blue, icon: "layers" }),
  box(430, 340, 300, 110, "체인 2 · 8M", "블록 8층", { fill: C.blue, icon: "layers" }),
  box(430, 490, 300, 110, "…", "", { fill: C.white }),
  box(430, 640, 300, 110, "체인 8 · 8M", "블록 8층", { fill: C.blue, icon: "layers" }),
  box(840, 300, 320, 190, "교차 간선", "Adapter (rank 16)\n후보 392개 중\nρ 만큼만 켠다", { fill: C.yellow, icon: "git-fork" }),
  box(840, 560, 320, 150, "층 Router", "다음 층에서\n어느 체인으로 갈지", { fill: C.violet, icon: "shuffle" }),
  arrow([[190, 320], [190, 420]]),
  arrow([[320, 495], [430, 245]]),
  arrow([[320, 495], [430, 395]]),
  arrow([[320, 495], [430, 695]]),
  arrow([[730, 395], [840, 395]], "ρ", { lx: 785, ly: 365, both: true }),
  arrow([[730, 695], [840, 635]]),
  frame(1260, 130, 560, 700, "비교 아키텍처 (P1 에서 같은 예산으로 조율)"),
  box(1300, 200, 480, 130, "B-5 Parallel-Mixing", "같은 블록 · 같은 그래프\n모든 경로 동시 활성", { fill: C.green, icon: "network" }),
  box(1300, 370, 480, 130, "Router 대조 (P3)", "학습 · 고정 무작위 · 해시", { fill: C.violet, icon: "route" }),
  box(1300, 540, 480, 120, "Dense B-1 ~ B-4", "8M · 64M 단일 모델", { fill: C.gray, icon: "box" }),
  box(1300, 700, 480, 100, "R1 재현 앵커", "Gate 2: 10 Seeds 10/10", { fill: C.gray, icon: "anchor" }),
]);

// 2. 실험 흐름 ------------------------------------------------------------------
const PW = 330, PH2 = 150, gx = [40, 430, 820, 1210, 1600];
save("02_phases", [
  head("실험 흐름: 사전등록 4판, run 525회", "점선 상자 = 사전등록 태그 (그 뒤 판정 기준 · 분석 코드 동결)"),
  box(gx[0], 140, PW, PH2, "P0 · Gate 2", "R1 10/10 Grokking\n음성 대조 우연 수준", { fill: C.gray, icon: "anchor" }),
  box(gx[1], 140, PW, PH2, "P1 파일럿", "7종 × 12회 = 84\n학습 설정 고르기", { fill: C.gray, icon: "sliders-horizontal" }),
  box(gx[2], 140, PW, PH2, "prereg-v1", "11-28 · H1 · H2 · H3", { fill: C.white, dashed: true, stroke: SUB, icon: "lock" }),
  box(gx[3], 140, PW, PH2, "P2 · P3 · P4", "밀도 · Router 대조\n60 + 60 + 160", { fill: C.blue, icon: "flask-conical" }),
  box(gx[4], 140, PW, PH2, "판정 v1", "H3 · H2 지지 안 됨\nH1 판정 불가", { fill: C.red, icon: "scale" }),
  box(gx[0], 440, PW, PH2, "prereg-v2", "12-02 · H8 · H9 · H2b", { fill: C.white, dashed: true, stroke: SUB, icon: "lock" }),
  box(gx[1], 440, PW, PH2, "P3b · P5", "분배 강제 · rank · 15 + 60\nH8 · H9 · H2b 지지 안 됨", { fill: C.blue, icon: "flask-conical" }),
  box(gx[2], 440, PW, PH2, "prereg-v2.1", "12-04 · H5", { fill: C.white, dashed: true, stroke: SUB, icon: "lock" }),
  box(gx[3], 440, PW, PH2, "P6", "중요 경로 마스크 · 45\nH5 지지 안 됨", { fill: C.blue, icon: "flask-conical" }),
  box(gx[4], 440, PW, PH2, "prereg-v2.2", "12-06 · H7 · lockbox", { fill: C.white, dashed: true, stroke: SUB, icon: "lock" }),
  box(gx[4], 700, PW, PH2, "P7 add113", "외부 검증 · 25\nH7 지지 안 됨", { fill: C.blue, icon: "flask-conical" }),
  box(gx[2], 700, 2 * PW + 60, PH2, "최종 종합", "확증 가설 8개 · 지지 0\n(지지 안 됨 7 · 판정 불가 1)", { fill: C.red, icon: "scale" }),
  arrow([[gx[0] + PW, 215], [gx[1], 215]]),
  arrow([[gx[1] + PW, 215], [gx[2], 215]]),
  arrow([[gx[2] + PW, 215], [gx[3], 215]]),
  arrow([[gx[3] + PW, 215], [gx[4], 215]]),
  arrow([[gx[4] + PW / 2, 290], [gx[4] + PW / 2, 360], [gx[0] + PW / 2, 360], [gx[0] + PW / 2, 440]], "탐색에서 새 질문: 구조 효과는 어디서 오나", { lx: 1010, ly: 330 }),
  arrow([[gx[0] + PW, 515], [gx[1], 515]]),
  arrow([[gx[1] + PW, 515], [gx[2], 515]]),
  arrow([[gx[2] + PW, 515], [gx[3], 515]]),
  arrow([[gx[3] + PW, 515], [gx[4], 515]]),
  arrow([[gx[4] + PW / 2, 590], [gx[4] + PW / 2, 700]]),
  arrow([[gx[4], 775], [gx[2] + 2 * PW + 60, 775]]),
]);

// 3. run 한 번의 데이터 흐름 --------------------------------------------------------
const cx = [40, 420, 800, 1180], CW = 320, CH = 140;
save("03_run_dataflow", [
  head("run 한 번이 판정까지 가는 길", "원장은 코드만 쓴다 (append-only) · 동결 파일을 고치면 커밋 훅이 Deviation 트레일러를 요구"),
  box(cx[0], 140, CW, CH, "1 설정", "configs/ YAML\n해시 = config_sha256", { fill: C.gray, icon: "file-cog" }),
  box(cx[1], 140, CW, CH, "2 대기열", "run_queue.py\nSSH 와 분리 실행", { fill: C.gray, icon: "list-ordered" }),
  box(cx[2], 140, CW, CH, "3 학습", "train.py · 조기 종료\nt0 체크포인트", { fill: C.yellow, icon: "cpu" }),
  box(cx[3], 140, CW, CH, "4 원장 1행", "LEDGER.tsv\nT_grok · 중도절단", { fill: C.blue, icon: "book-open" }),
  box(cx[3], 390, CW, CH, "5 산출물", "runs/<run_id>/\n지표 · 가중치 sha256", { fill: C.blue, icon: "folder-archive" }),
  box(cx[2], 390, CW, CH, "6 record 커밋", "코드와 섞지 않음\n트레일러 검사", { fill: C.violet, icon: "git-commit-horizontal" }),
  box(cx[1], 390, CW, CH, "7 동결 분석", "analyze_*.py\n사전등록 5절 그대로", { fill: C.green, icon: "lock" }),
  box(cx[0], 390, CW, CH, "8 판정", "reports/<단계>/\nHolm · TOST · ΔAIC", { fill: C.red, icon: "scale" }),
  arrow([[cx[0] + CW, 210], [cx[1], 210]]),
  arrow([[cx[1] + CW, 210], [cx[2], 210]]),
  arrow([[cx[2] + CW, 210], [cx[3], 210]]),
  arrow([[cx[3] + CW / 2, 280], [cx[3] + CW / 2, 390]]),
  arrow([[cx[3], 460], [cx[2] + CW, 460]]),
  arrow([[cx[2], 460], [cx[1] + CW, 460]]),
  arrow([[cx[1], 460], [cx[0] + CW, 460]]),
]);
