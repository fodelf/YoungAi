/* 语言切换 + 浅深主题切换 + 代码块复制 + 指南页目录高亮。不用框架: 网站就两页。 */
(function () {
  var root = document.documentElement;
  var LKEY = "youngai.lang";
  var TKEY = "youngai.theme";

  function lsGet(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
  function lsSet(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* 隐私模式忽略 */ } }

  function applyLang(l) {
    root.setAttribute("data-l", l);
    root.lang = l === "zh" ? "zh-CN" : "en";
    var t = document.querySelector("title");
    if (t && t.dataset[l]) t.textContent = t.dataset[l];
    document.querySelectorAll(".lang-btn").forEach(function (b) { b.textContent = l === "zh" ? "EN" : "中文"; });
  }

  function currentTheme() {
    var saved = lsGet(TKEY);
    if (saved === "light" || saved === "dark") return saved;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  var SUN = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>';
  var MOON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79z"/></svg>';

  function applyTheme(th) {
    if (th === "light" || th === "dark") root.setAttribute("data-theme", th);
    var active = th || currentTheme();
    document.querySelectorAll(".theme-btn").forEach(function (b) {
      b.innerHTML = active === "dark" ? SUN : MOON;
      b.setAttribute("aria-label", active === "dark" ? "Switch to light mode" : "Switch to dark mode");
    });
  }

  var q = new URLSearchParams(location.search);
  var ql = q.get("lang");
  var l = ql === "en" || ql === "zh" ? ql : lsGet(LKEY) || ((navigator.language || "").toLowerCase().indexOf("zh") === 0 ? "zh" : "en");
  applyLang(l);
  var qt = q.get("theme");
  var st = qt === "dark" || qt === "light" ? qt : lsGet(TKEY);
  if (st === "dark" || st === "light") root.setAttribute("data-theme", st);

  document.addEventListener("DOMContentLoaded", function () {
    applyLang(root.getAttribute("data-l"));
    applyTheme(root.getAttribute("data-theme"));

    document.querySelectorAll(".lang-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        var n = root.getAttribute("data-l") === "zh" ? "en" : "zh";
        applyLang(n); lsSet(LKEY, n);
      });
    });

    document.querySelectorAll(".theme-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        var cur = root.getAttribute("data-theme") || currentTheme();
        var next = cur === "dark" ? "light" : "dark";
        applyTheme(next); lsSet(TKEY, next);
      });
    });

    document.querySelectorAll("pre").forEach(function (pre) {
      var b = document.createElement("button");
      b.className = "copy"; b.type = "button"; b.textContent = "Copy";
      b.addEventListener("click", function () {
        var text = (pre.querySelector("code") || pre).innerText;
        navigator.clipboard && navigator.clipboard.writeText(text).then(function () {
          b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1400);
        });
      });
      pre.appendChild(b);
    });

    var links = Array.prototype.slice.call(document.querySelectorAll(".toc a[href^='#']"));
    if (links.length && "IntersectionObserver" in window) {
      var byId = {};
      links.forEach(function (a) { byId[a.getAttribute("href").slice(1)] = a; });
      var io = new IntersectionObserver(function (es) {
        es.forEach(function (e) {
          if (!e.isIntersecting) return;
          links.forEach(function (a) { a.classList.remove("on"); });
          var a = byId[e.target.id]; if (a) a.classList.add("on");
        });
      }, { rootMargin: "-80px 0px -70% 0px" });
      Object.keys(byId).forEach(function (id) { var s = document.getElementById(id); if (s) io.observe(s); });
    }
  });
})();
