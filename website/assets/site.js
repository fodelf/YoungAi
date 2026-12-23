/* YoungAi 官网交互脚本（零依赖）：
   双语切换 + 深浅主题 + OS 智能下载 + 3D 视窗微倾 + 滚动入场 + 硬件实时流式模拟器 + Skydive 桌面互动演示 + 指南目录/复制 */
(function () {
  var root = document.documentElement;
  var LKEY = "youngai.lang";
  var TKEY = "youngai.theme";

  function lsGet(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
  function lsSet(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
  function lang() { return root.getAttribute("data-l") === "en" ? "en" : "zh"; }

  var SUN = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>';
  var MOON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79z"/></svg>';

  function defaultTheme() {
    var def = root.getAttribute("data-default-theme");
    if (def === "dark" || def === "light") return def;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function applyTheme(th) {
    var active = (th === "light" || th === "dark") ? th : defaultTheme();
    root.setAttribute("data-theme", active);
    document.querySelectorAll(".theme-btn").forEach(function (b) {
      b.innerHTML = active === "dark" ? SUN : MOON;
      b.setAttribute("aria-label", active === "dark" ? "Switch to light mode" : "Switch to dark mode");
    });
  }

  var onLangChange = [];
  function applyLang(l) {
    root.setAttribute("data-l", l);
    root.lang = l === "zh" ? "zh-CN" : "en";
    var t = document.querySelector("title");
    if (t && t.dataset[l]) t.textContent = t.dataset[l];
    document.querySelectorAll(".lang-btn").forEach(function (b) { b.textContent = l === "zh" ? "EN" : "中文"; });
    onLangChange.forEach(function (fn) { fn(l); });
  }

  // 首帧立即应用，避免闪烁
  var q = new URLSearchParams(location.search);
  var ql = q.get("lang");
  var initL = ql === "en" || ql === "zh" ? ql : lsGet(LKEY) || ((navigator.language || "").toLowerCase().indexOf("zh") === 0 ? "zh" : "en");
  applyLang(initL);
  var qt = q.get("theme");
  var initT = (qt === "dark" || qt === "light") ? qt : (lsGet(TKEY) || defaultTheme());
  root.setAttribute("data-theme", initT);

  document.addEventListener("DOMContentLoaded", function () {
    applyLang(root.getAttribute("data-l"));
    applyTheme(root.getAttribute("data-theme"));

    document.querySelectorAll(".lang-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        var n = lang() === "zh" ? "en" : "zh";
        applyLang(n); lsSet(LKEY, n);
      });
    });

    document.querySelectorAll(".theme-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        var cur = root.getAttribute("data-theme") || defaultTheme();
        var next = cur === "dark" ? "light" : "dark";
        applyTheme(next); lsSet(TKEY, next);
      });
    });

    // 1. OS 智能下载按钮文案
    var ua = (navigator.userAgent || "").toLowerCase();
    var osKey = ua.indexOf("mac") >= 0 ? "mac" : ua.indexOf("win") >= 0 ? "win" : ua.indexOf("linux") >= 0 ? "linux" : "all";
    var osLabels = {
      zh: { mac: "免费下载 macOS 版", win: "免费下载 Windows 版", linux: "免费下载 Linux 版", all: "免费下载桌面客户端" },
      en: { mac: "Download for macOS", win: "Download for Windows", linux: "Download for Linux", all: "Download Desktop App" }
    };
    function syncOsCta(l) {
      document.querySelectorAll("[data-os-cta]").forEach(function (el) {
        el.textContent = osLabels[l][osKey];
      });
    }
    onLangChange.push(syncOsCta);
    syncOsCta(lang());

    // 2. 滚动入场动画（已在视口内的元素立即显示，滚动进入的元素柔和上浮）
    var reveals = document.querySelectorAll(".reveal");
    if (reveals.length) {
      var vh = window.innerHeight || 900;
      reveals.forEach(function (el) {
        if (el.getBoundingClientRect().top < vh * 0.96) el.classList.add("in");
      });
      if ("IntersectionObserver" in window) {
        var rio = new IntersectionObserver(function (es) {
          es.forEach(function (e) {
            if (e.isIntersecting) { e.target.classList.add("in"); rio.unobserve(e.target); }
          });
        }, { threshold: 0.05 });
        reveals.forEach(function (el) { if (!el.classList.contains("in")) rio.observe(el); });
      } else {
        reveals.forEach(function (el) { el.classList.add("in"); });
      }
    }

    // 3. 首屏 3D 微倾视窗 + Bento 光斑
    var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var tilt = document.getElementById("hero-tilt");
    if (tilt && !reduceMotion && window.matchMedia && window.matchMedia("(pointer: fine)").matches) {
      tilt.addEventListener("mousemove", function (e) {
        var r = tilt.getBoundingClientRect();
        var px = (e.clientX - r.left) / r.width;
        var py = (e.clientY - r.top) / r.height;
        var rx = (0.5 - py) * 5.5;
        var ry = (px - 0.5) * 6.5;
        tilt.style.transform = "rotateX(" + rx.toFixed(2) + "deg) rotateY(" + ry.toFixed(2) + "deg)";
        tilt.style.setProperty("--gx", (px * 100).toFixed(1) + "%");
        tilt.style.setProperty("--gy", (py * 100).toFixed(1) + "%");
      });
      tilt.addEventListener("mouseleave", function () {
        tilt.style.transform = "rotateX(0deg) rotateY(0deg)";
      });
    }
    document.querySelectorAll(".b-card").forEach(function (card) {
      card.addEventListener("mousemove", function (e) {
        var r = card.getBoundingClientRect();
        card.style.setProperty("--mx", (e.clientX - r.left) + "px");
        card.style.setProperty("--my", (e.clientY - r.top) + "px");
      });
    });

    // 4. 硬件实时流式体验模拟器
    var simRoot = document.getElementById("sim-root");
    if (simRoot) {
      var SIM = {
        mac16: {
          tps: 34, bars: [74, 96, 100],
          zh: {
            rec: "推荐：Qwen4（轻巧全能）",
            title: "日常笔记本，离线照样丝滑",
            desc: "合上网络在高铁或咖啡馆也能随时写代码、改文档、查资料——内存稳稳装下，不卡顿不发热失控。",
            speed: "~34 字/秒 · 零卡顿",
            model: "本地运行：Qwen4 · 16 GB MacBook",
            q: "帮我写一段定时备份本地笔记的脚本，出错时发系统通知。",
            a: "好的，已为你准备好零依赖备份方案：\n\n1. 每天 22:00 自动将 ~/Notes 增量同步到备份目录\n2. 自动保留最近 14 天快照，不占多余空间\n3. 若磁盘不足或同步失败，立即弹出 macOS 系统提醒\n\n已全程在本机离线生成，你的笔记路径与内容不会上传云端。"
          },
          en: {
            rec: "Recommended: Qwen4 (Fast & Versatile)",
            title: "Smooth flagship AI on an everyday laptop",
            desc: "Code, draft docs, and brainstorm on a flight or in a cafe with Wi-Fi off — fits comfortably in 16 GB memory with zero swap.",
            speed: "~34 tok/s · 0 swaps",
            model: "Local: Qwen4 · 16 GB MacBook",
            q: "Write a lightweight local backup script for my notes with desktop alerts.",
            a: "Here is a clean, zero-dependency backup flow:\n\n1. Syncs ~/Notes incrementally every night at 10 PM\n2. Keeps the last 14 rolling snapshots automatically\n3. Triggers a native macOS alert if anything fails\n\nGenerated 100% offline on your Mac — nothing leaves your laptop."
          }
        },
        rtx: {
          tps: 92, bars: [92, 90, 100],
          zh: {
            rec: "推荐：Qwen4 + DeepSeek-V4.1 双模型",
            title: "日常问答秒回，硬核难题直接上满血深度思考",
            desc: "日常用 Qwen4 如飞般流畅；遇到长篇代码重构或复杂调研，自动协同显卡、内存与固态硬盘跑起原版 510 GB 的 DeepSeek-V4.1。",
            speed: "~92 字/秒 · 瞬间响应",
            model: "本地运行：Qwen4 / DeepSeek-V4.1 · 家用独显电脑",
            q: "分析这周交易数据库里波动最大的 5 个标的，画一张趋势对比图。",
            a: "已通过只读连接器查询最近 7 天数据（0 写入风险）：\n\n• 标的 A：周振幅 +14.2%，成交量较均值放大 2.3 倍\n• 标的 B：连续 4 日净流入，回撤控制在 1.8% 内\n• 已生成带交互悬停提示的趋势对比网页，可直接下载或分享。\n\n全过程仅在本机显卡与内网完成，业务数据零外泄。"
          },
          en: {
            rec: "Recommended: Qwen4 + DeepSeek-V4.1",
            title: "Instant replies daily, full flagship reasoning on demand",
            desc: "Fly through everyday coding on Qwen4, or automatically pool GPU, RAM, and SSD to run the full 1M-context DeepSeek-V4.1 at home.",
            speed: "~92 tok/s · Instant flow",
            model: "Local: Qwen4 / DeepSeek-V4.1 · Home RTX PC",
            q: "Query the top 5 movers from my local database this week and chart them.",
            a: "Read-only query finished across 7 days of local records:\n\n• Asset A: +14.2% weekly swing, 2.3x average volume\n• Asset B: 4-day steady inflow, max drawdown 1.8%\n• Built an interactive SVG comparison chart right below your chat.\n\nYour database credentials and rows never leave your desk."
          }
        },
        studio: {
          tps: 110, bars: [100, 100, 100],
          zh: {
            rec: "推荐：双旗舰整包常驻",
            title: "把整座 AI 机房，安静地放进桌面小盒子",
            desc: "双模型完整常驻大内存，百万字超长资料一眼读完，代码与长报告如瀑布般涌出，全家或小团队都能通过内网共享。",
            speed: "最高 110 字/秒 · 满血常驻",
            model: "本地运行：双旗舰常驻 · Mac Studio / DGX Spark",
            q: "读完这三份 PDF 财报和项目源码，整理一份 10 页汇报 PPT 并配一段介绍视频。",
            a: "已离线读取全部 3 份财报（共 18.4 万字）与核心源码：\n\n✓ 已生成 10 页深色科技风汇报 PPT（含 3 张原生数据图表）\n✓ 已导出带中文字幕与自然旁白的 30 秒 MP4 介绍动画\n✓ 所有成品已准备好，点击即可下载或一键分享到手机。\n\n全程 0 云端费用，随时支持手机远程访问。"
          },
          en: {
            rec: "Recommended: Both Flagships Resident",
            title: "A quiet personal AI data center on your desk",
            desc: "Keep both flagship models resident in memory, read million-token contexts in seconds, and share privately with your phone or team.",
            speed: "Up to 110 tok/s · Peak local",
            model: "Local: Full Residency · Mac Studio / DGX Spark",
            q: "Read these 3 annual reports and our repo, then build a 10-slide deck and a 30s video.",
            a: "Finished analyzing all 3 reports and repository files locally:\n\n✓ Created a 10-slide dark-theme deck with 3 native charts\n✓ Rendered a 30-second narrated MP4 product walkthrough\n✓ Ready to download or push straight to your phone.\n\nZero API fees. 100% private on your workstation."
          }
        }
      };

      var curDev = "mac16";
      var streamTimer = null;
      var elRec = document.getElementById("sim-rec");
      var elTitle = document.getElementById("sim-title");
      var elDesc = document.getElementById("sim-desc");
      var elModel = document.getElementById("sim-model");
      var elSpeed = document.getElementById("sim-speed");
      var elQ = document.getElementById("sim-q");
      var elA = document.getElementById("sim-a");
      var elBars = [document.getElementById("m-bar-1"), document.getElementById("m-bar-2"), document.getElementById("m-bar-3")];
      var elVals = [document.getElementById("m-val-1"), document.getElementById("m-val-2"), document.getElementById("m-val-3")];

      function runSim(devKey) {
        curDev = devKey;
        if (streamTimer) { clearInterval(streamTimer); streamTimer = null; }
        simRoot.querySelectorAll(".dev-tab").forEach(function (b) {
          b.classList.toggle("on", b.dataset.dev === devKey);
        });
        var d = SIM[devKey];
        var txt = d[lang()];
        elRec.textContent = txt.rec;
        elTitle.textContent = txt.title;
        elDesc.textContent = txt.desc;
        elModel.textContent = txt.model;
        elSpeed.textContent = txt.speed;
        elQ.textContent = txt.q;
        var valLabels = lang() === "zh"
          ? [d.tps + " 字/秒", devKey === "mac16" ? "16 GB 零换页" : devKey === "rtx" ? "自动协同显存/SSD" : "整包常驻内存", "¥0 / 100% 本地"]
          : [d.tps + " tok/s", devKey === "mac16" ? "16 GB · 0 swap" : devKey === "rtx" ? "Auto GPU/RAM/SSD" : "Fully resident", "$0 · 100% Local"];
        for (var i = 0; i < 3; i++) {
          if (elBars[i]) elBars[i].style.width = d.bars[i] + "%";
          if (elVals[i]) elVals[i].textContent = valLabels[i];
        }
        var full = txt.a;
        if (reduceMotion) {
          elA.textContent = full;
          return;
        }
        var idx = 0;
        var step = devKey === "mac16" ? 1 : devKey === "rtx" ? 2 : 3;
        var interval = devKey === "mac16" ? 28 : 22;
        elA.innerHTML = '<span class="cursor-blink"></span>';
        streamTimer = setInterval(function () {
          idx += step;
          if (idx >= full.length) {
            elA.textContent = full;
            clearInterval(streamTimer);
            streamTimer = null;
          } else {
            elA.textContent = full.slice(0, idx);
            var cur = document.createElement("span");
            cur.className = "cursor-blink";
            elA.appendChild(cur);
          }
        }, interval);
      }

      simRoot.querySelectorAll(".dev-tab").forEach(function (b) {
        b.addEventListener("click", function () { runSim(b.dataset.dev); });
      });
      var replayBtn = document.getElementById("sim-replay");
      if (replayBtn) replayBtn.addEventListener("click", function () { runSim(curDev); });
      onLangChange.push(function () { runSim(curDev); });

      if ("IntersectionObserver" in window) {
        var started = false;
        var sio = new IntersectionObserver(function (es) {
          if (!started && es[0].isIntersecting) { started = true; runSim("mac16"); sio.disconnect(); }
        }, { threshold: 0.15 });
        sio.observe(simRoot);
      } else {
        runSim("mac16");
      }
    }

    // 5. Skydive 桌面操控互动演示（含真实双击 Esc 急停）
    var skyRoot = document.getElementById("sky-demo");
    if (skyRoot) {
      var curSky = "guide";
      var skyTimers = [];
      var hud = document.getElementById("mock-hud");
      var hudTxt = document.getElementById("mock-hud-txt");
      var callout = document.getElementById("mock-callout");
      var ring = document.getElementById("mock-ring");
      var cursor = document.getElementById("mock-cursor");
      var guard = document.getElementById("mock-guard");
      var floatTxt = document.getElementById("mock-float-txt");
      var toast = document.getElementById("mock-toast");
      var rowDark = document.getElementById("mr-dark");
      var togDark = document.getElementById("mt-dark");
      var rowFiles = document.getElementById("mr-files");
      var rowPay = document.getElementById("mr-pay");

      var SKY_TEXT = {
        zh: {
          guide: { prompt: "「深色模式在哪开？指给我看，别替我点」", hud: "Skydive 教学标注中", callout: "点这里开启深色模式 ↓" },
          act:   { prompt: "「帮我打开深色模式，再把桌面截图归档」", hud: "Skydive 正在执行 · 双击 Esc 秒停", filesDone: "已归档 12 张" },
          guard: { prompt: "「帮我点一下右下角的确认支付」", hud: "检测到支付操作 · 已暂停" }
        },
        en: {
          guide: { prompt: '"Where is Dark Mode? Just point — don\'t click"', hud: "Skydive guiding on screen", callout: "Click here for Dark Mode ↓" },
          act:   { prompt: '"Turn on Dark Mode and tidy my screenshots"', hud: "Skydive acting · Double-Esc to stop", filesDone: "12 sorted" },
          guard: { prompt: '"Go ahead and click Pay Now"', hud: "Payment detected · Paused" }
        }
      };

      function clearSkyTimers() {
        skyTimers.forEach(clearTimeout);
        skyTimers = [];
      }
      function later(ms, fn) { skyTimers.push(setTimeout(fn, ms)); }

      function resetStage() {
        clearSkyTimers();
        hud.classList.remove("show");
        callout.classList.remove("show");
        ring.classList.remove("show", "danger");
        cursor.classList.remove("show");
        guard.classList.remove("show");
        toast.classList.remove("show");
        rowDark.classList.remove("lit", "done");
        togDark.classList.remove("on");
        rowFiles.classList.remove("lit", "done");
        rowPay.classList.remove("warn-row");
        cursor.style.left = "22%";
        cursor.style.top = "64%";
        ring.style.left = "74%";
        ring.style.top = "39%";
      }

      function playSky(mode) {
        curSky = mode;
        skyRoot.querySelectorAll(".sky-btn").forEach(function (b) {
          b.classList.toggle("on", b.dataset.sky === mode);
        });
        resetStage();
        var t = SKY_TEXT[lang()][mode];
        floatTxt.textContent = t.prompt;
        hudTxt.textContent = t.hud;

        if (mode === "guide") {
          callout.textContent = t.callout;
          later(320, function () { hud.classList.add("show"); });
          later(650, function () {
            rowDark.classList.add("lit");
            ring.style.left = "79%"; ring.style.top = "45%";
            ring.classList.add("show");
            callout.classList.add("show");
          });
        } else if (mode === "act") {
          later(250, function () { hud.classList.add("show"); cursor.classList.add("show"); });
          later(600, function () { cursor.style.left = "78%"; cursor.style.top = "45%"; });
          later(1250, function () {
            ring.style.left = "79%"; ring.style.top = "45%";
            ring.classList.add("show");
            togDark.classList.add("on");
            rowDark.classList.add("done");
          });
          later(1850, function () {
            ring.classList.remove("show");
            cursor.style.left = "30%"; cursor.style.top = "62%";
          });
          later(2500, function () {
            ring.style.left = "30%"; ring.style.top = "62%";
            ring.classList.add("show");
            rowFiles.classList.add("done");
          });
        } else if (mode === "guard") {
          later(250, function () { hud.classList.add("show"); cursor.classList.add("show"); });
          later(600, function () { cursor.style.left = "74%"; cursor.style.top = "62%"; });
          later(1250, function () {
            rowPay.classList.add("warn-row");
            ring.style.left = "74%"; ring.style.top = "62%";
            ring.classList.add("show", "danger");
            guard.classList.add("show");
          });
        }
      }

      function triggerEmergencyStop() {
        resetStage();
        toast.classList.add("show");
        later(1700, function () { toast.classList.remove("show"); });
      }

      skyRoot.querySelectorAll(".sky-btn").forEach(function (b) {
        b.addEventListener("click", function () { playSky(b.dataset.sky); });
      });
      var escBtn = document.getElementById("sky-esc-btn");
      var hudStop = document.getElementById("mock-hud-stop");
      if (escBtn) escBtn.addEventListener("click", triggerEmergencyStop);
      if (hudStop) hudStop.addEventListener("click", triggerEmergencyStop);

      // 真实监听页面双击 Esc（500ms 内）
      var lastEsc = 0;
      document.addEventListener("keydown", function (e) {
        if (e.key !== "Escape") return;
        var now = Date.now();
        if (now - lastEsc < 550) {
          lastEsc = 0;
          triggerEmergencyStop();
        } else {
          lastEsc = now;
        }
      });

      onLangChange.push(function () { playSky(curSky); });

      if ("IntersectionObserver" in window) {
        var skyStarted = false;
        var kio = new IntersectionObserver(function (es) {
          if (!skyStarted && es[0].isIntersecting) { skyStarted = true; playSky("guide"); kio.disconnect(); }
        }, { threshold: 0.15 });
        kio.observe(skyRoot);
      } else {
        playSky("guide");
      }
    }

    // 6. 实拍场景切换器（代码工作台 vs 离线 SVG 创作）
    var pv = document.getElementById("pv-switch");
    if (pv) {
      pv.querySelectorAll("[data-pv]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          var id = btn.dataset.pv;
          pv.querySelectorAll("[data-pv]").forEach(function (b) { b.classList.toggle("on", b === btn); });
          pv.querySelectorAll(".pv-pane").forEach(function (p) { p.classList.toggle("on", p.dataset.pane === id); });
        });
      });
    }

    // 7. 指南页代码块复制 + 目录高亮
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
