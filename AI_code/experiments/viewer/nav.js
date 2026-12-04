// 모든 페이지 공통 메뉴: 메뉴를 바꿀 때는 이 파일만 고치면 됨
(() => {
  const MENU = [
    { href: "/", label: "홈" },
    { href: "/clusters", label: "클러스터 비교" },
    { href: "/user", label: "유저 선호" },
    { href: "/contact", label: "연락 분석" },
    { href: "/recommend", label: "피드 추천" },
    { href: "/tendency", label: "성향분석(메세지기반)" },
    { href: "/tendency/behavior", label: "성향분석(행동점유율)" },
    { href: "/prediction", label: "유저별 예측률" },
    { href: "/compare", label: "모의 피드 비교" },
    { href: "/live", label: "실서비스 비교" },
    { href: "/lab", label: "실험", match: "/lab" },
  ];
  const style = document.createElement("style");
  style.textContent = `
    .site-nav { background: var(--panel); border-bottom: 1px solid var(--line); padding: 0 16px;
                display: flex; flex-wrap: wrap; gap: 2px 18px; }
    .site-nav a { color: var(--muted); text-decoration: none; font-size: 13.5px; padding: 9px 0 7px;
                  border-bottom: 2px solid transparent; }
    .site-nav a:hover { color: var(--text); }
    .site-nav a[aria-current="page"] { color: var(--text); font-weight: 600; border-bottom-color: var(--accent); }`;
  document.head.appendChild(style);
  document.addEventListener("DOMContentLoaded", () => {
    const nav = document.createElement("nav");
    nav.className = "site-nav";
    nav.setAttribute("aria-label", "메뉴");
    nav.innerHTML = MENU.map(m =>
      `<a href="${m.href}"${(location.pathname === m.href || (m.match && location.pathname.startsWith(m.match))) ? ' aria-current="page"' : ""}>${m.label}</a>`).join("");
    document.body.prepend(nav);
  });
})();
