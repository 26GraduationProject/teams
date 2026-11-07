// 꺾은선 그래프 공통 코드 (유저 선호, 성향 분석 페이지)
const SHORT = { prod1: "운영(6월)", m1: "학습1 PCA", m2: "학습2 PCA제거", m3: "학습3 SigLIP2", m4: "학습4 DINOv2" };

// 변화율: 순위가 하나 늘 때 늘어나는 점유율. 유저 한 명의 값은 들쭉날쭉해서 5개 구간 평균을 냄
function rateBlocks(blocks, smooth) {
  const rate = (curve) => {
    const d = curve.map((v, i) => (v ?? 0) - (i ? (curve[i - 1] ?? 0) : 0));
    if (!smooth) return d;
    return d.map((_, i) => {
      const w = d.slice(Math.max(0, i - 2), i + 3);
      return w.reduce((a, b) => a + b, 0) / w.length;
    });
  };
  return blocks.map(b => ({ ...b, models: b.models.map(m => ({ ...m, curve: rate(m.curve) })) }));
}

function niceMax(v) {
  const base = 10 ** Math.floor(Math.log10(v || 0.01));
  return [1, 2, 2.5, 5, 10].map(x => x * base).find(x => x >= v) ?? v;
}

function lineChart(block, topN, opts = {}) {
  const yMax = opts.yMax ?? 1;
  const fmtTick = opts.fmtTick ?? ((v) => `${v * 100}%`);
  const fmtValue = opts.fmtValue ?? ((v) => `${(v * 100).toFixed(1)}%`);
  const W = 560, H = 260, L = 42, R = opts.right ?? 126, T = 10, B = 30;
  const shortName = (m) => SHORT[m.group] || m.label;
  const N = Math.max(...block.models.map(m => m.curve.length));
  const x = (n) => L + (n - 1) / (N - 1) * (W - L - R);
  const y = (v) => T + (1 - v / yMax) * (H - T - B);
  const ticks = [0, .25, .5, .75, 1].map(f => f * yMax);
  const wrap = document.createElement("div"); wrap.className = "chart";
  wrap.innerHTML = `<h4>${opts.title ?? `K=${block.k}`}</h4>`;
  const series = block.models.filter(m => m.total > 0);
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${opts.title ?? `K=${block.k}`} ${opts.name ?? "누적 점유율"}"><g class="grid">`;
  for (const v of ticks) svg += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>`;
  svg += `</g><g class="axis">`;
  for (const v of ticks) svg += `<text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${fmtTick(v)}</text>`;
  for (const n of (opts.xTicks ?? [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]).filter(n => n <= N))
    svg += `<text x="${x(n)}" y="${H - B + 16}" text-anchor="middle">${n}</text>`;
  svg += `<text x="${(L + W - R) / 2}" y="${H - 2}" text-anchor="middle">상위 클러스터 수</text></g>`;
  for (const m of series) {
    const d = m.curve.map((v, i) => `${i ? "L" : "M"}${x(i + 1).toFixed(1)},${y(v).toFixed(1)}`).join("");
    svg += `<path class="series" d="${d}" stroke="var(--s-${m.group})"/>`;
  }
  // 선택한 상위 N 지점 표시 + 오른쪽에 그 지점의 값 (값 큰 순). markOf가 있으면 선마다 다른 지점
  const markOf = opts.markOf ?? (() => Math.min(topN, N));
  const mark = Math.min(topN ?? N, N);
  if (!opts.markOf) svg += `<line class="marker" x1="${x(mark)}" x2="${x(mark)}" y1="${T}" y2="${H - B}"/>`;
  for (const m of series) svg += `<circle class="dot" r="${opts.markOf ? 5 : 3.5}" cx="${x(markOf(m))}" cy="${y(m.curve[markOf(m) - 1])}" fill="var(--s-${m.group})"/>`;
  svg += `<text class="markerlabel" x="${W - R + 8}" y="${T + 10}">${opts.markOf ? "선택한 N" : `상위 ${mark}개`}</text>`;
  [...series].sort((a, b) => b.curve[markOf(b) - 1] - a.curve[markOf(a) - 1]).forEach((m, i) => {
    const py = T + 28 + i * 15;
    svg += `<circle r="3.5" cx="${W - R + 12}" cy="${py - 4}" fill="var(--s-${m.group})"/>
      <text class="endlabel" x="${W - R + 20}" y="${py}">${shortName(m)} ${fmtValue(m.curve[markOf(m) - 1])}</text>`;
  });
  svg += `<line class="cross hidden" y1="${T}" y2="${H - B}"/><g class="dots"></g>
    <rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/></svg>`;
  wrap.insertAdjacentHTML("beforeend", svg);
  if (!series.length) { wrap.insertAdjacentHTML("beforeend", `<div class="empty">반응 없음</div>`); return wrap; }

  const el = wrap.querySelector("svg"), cross = el.querySelector(".cross"), dots = el.querySelector(".dots");
  const tip = document.createElement("div"); tip.className = "tip hidden"; wrap.appendChild(tip);
  const hit = el.querySelector("rect");
  hit.addEventListener("mousemove", (ev) => {
    const box = el.getBoundingClientRect(), scale = W / box.width;
    const px = (ev.clientX - box.left) * scale;
    const n = Math.min(N, Math.max(1, Math.round((px - L) / (W - L - R) * (N - 1) + 1)));
    cross.classList.remove("hidden");
    cross.setAttribute("x1", x(n)); cross.setAttribute("x2", x(n));
    dots.innerHTML = series.map(m => `<circle class="dot" r="4" cx="${x(n)}" cy="${y(m.curve[n - 1])}" fill="var(--s-${m.group})"/>`).join("");
    tip.innerHTML = `<div><span class="muted">상위 ${n}개</span></div>` +
      series.map(m => `<div><i style="background:var(--s-${m.group})"></i>${shortName(m)}<b>${fmtValue(m.curve[n - 1])}</b></div>`).join("");
    tip.classList.remove("hidden");
    const left = x(n) / scale + 12, wrapW = wrap.clientWidth;
    tip.style.left = (left + tip.offsetWidth > wrapW ? left - tip.offsetWidth - 24 : left) + "px";
    tip.style.top = "28px";
  });
  hit.addEventListener("mouseleave", () => { cross.classList.add("hidden"); dots.innerHTML = ""; tip.classList.add("hidden"); });
  return wrap;
}
