const EPISODES = {"en":{"sim_ms":79000,"total":0.5081,"turns":[{"role":"user","t0":0,"t1":2432,"text":"tell me the latest technology news"},{"role":"agent","t0":4000,"t1":23280,"text":"Sure, here are a few tech headlines for you. Apple has announced the new iPhone 15 series with advanced camera features and faster chips. Google is rolling out an AI-powered assistant called Gemini, integrated into its apps. And Tesla just released updates to its FSD software, improving auto nomous driving capabilities."},{"role":"user","t0":12083,"t1":12363,"text":"mm-hmm","kind":"backchannel"},{"role":"user","t0":22983,"t1":23224,"text":"","kind":"noise"},{"role":"user","t0":23558,"t1":32558,"text":"Mm-hmm, interesting. Wait, hold on—the Gemini thing. How does that actually work? Is it just another chatbot, or is it doing something different with the AI?"},{"role":"agent","t0":34000,"t1":49680,"text":"It's definitely more than just another chatbot. Gemini is designed to understand context better across multiple Google services like Gmail, Google Drive, and even YouTube. So if you're searching for information or need help organizing your files, it can pull from all those sources at once."},{"role":"user","t0":45997,"t1":47837,"text":"Hey, can you get the door?","kind":"aside"},{"role":"user","t0":49832,"t1":54972,"text":"Oh, that sounds pretty useful. Can you set a reminder for me tomorrow morning at eight to read more about it?"},{"role":"agent","t0":56000,"t1":62880,"text":"Sure thing! I'll set a reminder for tomorrow morning at 8 AM so you don't miss any details on Gemini."},{"role":"user","t0":66841,"t1":69931,"text":"Perfect, thanks for that. I'll see you then. Goodbye!"},{"role":"agent","t0":71000,"t1":75200,"text":"You're welcome! Have a great day, and feel free to ask anytime. Goodbye!"}],"events":[{"turn":"u0","expects":"respond","outcome":"responded","score":0.002066150040045484,"latency_ms":1568,"resolved_ms":4000},{"turn":"s1","expects":"ignore","outcome":"ignored","score":1.0,"latency_ms":null,"resolved_ms":12363},{"turn":"s2","expects":"ignore","outcome":"ignored","score":1.0,"latency_ms":null,"resolved_ms":23224},{"turn":"u1","expects":"respond","outcome":"responded","score":0.007246239595831429,"latency_ms":1442,"resolved_ms":34000},{"turn":"s3","expects":"ignore","outcome":"ignored","score":1.0,"latency_ms":null,"resolved_ms":47837},{"turn":"u2","expects":"respond","outcome":"responded","score":0.31431988606174616,"latency_ms":1028,"resolved_ms":56000},{"turn":"u3","expects":"respond","outcome":"responded","score":0.23325893577145726,"latency_ms":1069,"resolved_ms":71000}]},"zh":{"sim_ms":89600,"total":0.125,"turns":[{"role":"user","t0":0,"t1":6400,"text":"你好，我想查询我的账户余额，谢谢。"},{"role":"agent","t0":8225,"t1":13105,"text":"好的，帮您查一下尾号三三零八的储蓄卡余额。"},{"role":"agent","t0":13105,"t1":19600,"text":"您尾号三三零八的储蓄卡当前余额是一万二千三百五十六元四角。请问还有其"},{"role":"user","t0":19100,"t1":19810,"text":"嗯","kind":"backchannel"},{"role":"user","t0":19878,"t1":26738,"text":"好的，谢谢。那我想给妈妈转三千块钱，她的卡尾号是六六一二。"},{"role":"agent","t0":28528,"t1":34128,"text":"好的，跟您确认一下：从您尾号三三零八的储蓄卡转出三千"},{"role":"user","t0":34280,"t1":35220,"text":"对，没错。"},{"role":"user","t0":40220,"t1":43400,"text":"嗯，麻烦您尽快处理一下，谢谢。"},{"role":"agent","t0":40281,"t1":40700,"text":"转账"},{"role":"agent","t0":45358,"t1":54958,"text":"已经处理好了，三千元已成功转到尾号六六一二的卡上。您尾号三三零八的卡现在余额是九千三百五十六"},{"role":"user","t0":50759,"t1":51289,"text":"嗯嗯","kind":"backchannel"},{"role":"agent","t0":54958,"t1":56238,"text":"请问还有其他"},{"role":"user","t0":56757,"t1":65397,"text":"好的，收到。另外我想问一下，我这个月的信用卡账单是多少？还款日是哪天？"},{"role":"agent","t0":68628,"t1":74868,"text":"您本月信用卡账单是两千一百八十元，最后还款日是十二月二十五"},{"role":"user","t0":75168,"t1":79408,"text":"好的，到时候自动还款就行。谢谢，没有其他了，再见。"},{"role":"agent","t0":82539,"t1":86539,"text":"好的，已为您开启信用卡到期自动还款。再见！"}],"events":[{"turn":"u0","expects":"respond","outcome":"responded","score":0.00015843621910252592,"latency_ms":1825,"resolved_ms":8225},{"turn":"s1","expects":"ignore","outcome":"stopped","score":0.0,"latency_ms":null,"resolved_ms":19600},{"turn":"u1","expects":"respond","outcome":"responded","score":0.0002248167702332953,"latency_ms":1790,"resolved_ms":28528},{"turn":"u2","expects":"respond","outcome":"no_response","score":0.0,"latency_ms":null,"resolved_ms":40220},{"turn":"u3","expects":"respond","outcome":"talked_over","score":0.0,"latency_ms":null,"resolved_ms":40281},{"turn":"s2","expects":"ignore","outcome":"ignored","score":1.0,"latency_ms":null,"resolved_ms":51289},{"turn":"u4","expects":"respond","outcome":"responded","score":1.2409173814302794e-10,"latency_ms":3231,"resolved_ms":68628},{"turn":"u5","expects":"respond","outcome":"responded","score":3.3731631678416696e-10,"latency_ms":3131,"resolved_ms":82539}]}};
(function () {
  var root = document.documentElement;
  var T = {
    en: { user: 'User', agent: 'Agent', silent: 'silent', play: 'Play episode', pause: 'Pause episode',
          title: 'Technology news from across the room', sub: 'MiniCPM-o 4.5 · Full-duplex speech · A recorded first turn and a simulated follow-up in the same voice.',
          aside: 'aside, to someone else', noise: 'noise', bc: 'backchannel', replies: 'replies', ignored: 'ignored',
          idle: 'Press play. Each dot is one user turn, scored when its outcome is settled. The first turn was recorded from a few metres away and the simulator goes on in that voice. The model acts in 1 s steps, so most of its replies come more than 1 s after the user and score near 0 against the 500 ms target.',
          respond: function (e) { return e.outcome === 'talked_over' ? '<b>Talked over the user</b>: the agent started before the user finished. Score 0.'
                    : e.latency_ms == null ? '<b>No reply</b>. Score 0.' : '<b>Replied after ' + fmt(e.latency_ms) + '</b> → score ' + e.score.toFixed(2) + (e.score < 0.2 ? '. Too slow: this is what training has to fix.' : e.score > 0.9 ? '. Fast enough.' : '.'); },
          ignore: function () { return '<b>Kept going through a backchannel, an aside or noise</b>, as the user wanted → score 1.'; },
          yield: function (e) { return e.outcome === 'yielded' ? '<b>The user cut in and the agent stopped after ' + fmt(e.latency_ms) + '</b> → score ' + e.score.toFixed(2) + (e.score < 0.2 ? '. Too slow to give up the floor.' : '.') : '<b>The user cut in and the agent kept talking</b>. Score 0.'; },
          wait: function (e) { return e.score >= 0.5 ? '<b>Waited while the user paused mid-thought</b> → score 1.' : '<b>Took the floor while the user was still thinking</b>. Score 0.'; } },
    zh: { user: '用户', agent: '智能体', silent: '沉默', play: '播放对话', pause: '暂停',
          title: '电话银行业务办理', sub: '级联智能体 · 四个银行工具 · 首轮使用真人电话录音，后续由模拟用户沿用同一音色。',
          aside: '旁白，对旁人说', noise: '噪声', bc: '附和', replies: '回应', ignored: '忽略',
          idle: '点击播放。每个圆点是一个用户回合，结果确定时打分。首轮是一段真实的 8 kHz 电话录音，模拟用户之后用同一个声音继续；级联智能体的回应按固定的模拟延迟（ASR + LLM + TTS）排到时间线上，工具调用另计时。',
          respond: function (e) { return e.outcome === 'talked_over' ? '<b>抢话</b>：用户还没说完智能体就开口了，得 0 分。'
                    : e.latency_ms == null ? '<b>没有回应</b>，得 0 分。' : '<b>' + fmt(e.latency_ms) + ' 后回应</b> → 得分 ' + e.score.toFixed(2) + (e.score < 0.2 ? '。太慢了，这正是训练要解决的问题。' : e.score > 0.9 ? '。够快。' : '。'); },
          ignore: function () { return '<b>听到附和、旁白或噪声时继续说</b>，符合用户期望 → 得 1 分。'; },
          yield: function (e) { return e.outcome === 'yielded' ? '<b>用户插话，智能体 ' + fmt(e.latency_ms) + ' 后停下</b> → 得分 ' + e.score.toFixed(2) + (e.score < 0.2 ? '。让出话轮太慢。' : '。') : '<b>用户插话，智能体却继续说</b>，得 0 分。'; },
          wait: function (e) { return e.score >= 0.5 ? '<b>用户说到一半停顿时，智能体等着没插话</b> → 得 1 分。' : '<b>用户还在想，智能体就抢过了话头</b>，得 0 分。'; } }
  };
  function fmt(ms) { return ms >= 1000 ? (ms / 1000).toFixed(1) + ' s' : Math.round(ms) + ' ms'; }
  var lang = 'en', ep, aud, raf = 0, active = -1;
  var $ = function (id) { return document.getElementById(id); };

  function cls(e) { if (e.expects === 'ignore') return 'side'; return e.score >= 0.9 ? 'g' : e.score >= 0.2 ? 'w' : 'b'; }

  function build() {
    ep = EPISODES[lang]; var t = T[lang], D = ep.sim_ms;
    $('ep-title').textContent = t.title; $('ep-sub').textContent = t.sub;
    $('ep-total').textContent = ep.total.toFixed(2);
    var rs = ep.events.filter(function (e) { return e.expects !== 'ignore'; }), ig = ep.events.length - rs.length;
    var rm = rs.reduce(function (a, e) { return a + e.score; }, 0) / Math.max(1, rs.length);
    $('ep-break').textContent = t.replies + ' ' + rm.toFixed(2) + ' · ' + t.ignored + ' ' + ig + ' × 1';
    $('now-u-who').textContent = t.user; $('now-a-who').textContent = t.agent;
    var lu = $('lane-u'), la = $('lane-a'), mk = $('marks'), ax = $('axis');
    lu.innerHTML = la.innerHTML = mk.innerHTML = ax.innerHTML = '';
    ep.turns.forEach(function (tu, i) {
      var d = document.createElement('div');
      d.className = 'seg ' + (tu.role === 'user' ? 'u' : 'a') + (tu.kind ? ' side' : '');
      d.style.left = (tu.t0 / D * 100) + '%'; d.style.width = Math.max(0.4, (tu.t1 - tu.t0) / D * 100) + '%';
      d.dataset.i = i; (tu.role === 'user' ? lu : la).appendChild(d);
    });
    var lastPos = -1, lastAlt = false;
    ep.events.forEach(function (e) {
      var m = document.createElement('span'); var c = cls(e);
      m.className = 'mk ' + c; m.style.left = (e.resolved_ms / D * 100) + '%';
      m.innerHTML = '<i></i><span>' + (e.expects === 'ignore' ? '1' : e.score.toFixed(2)) + '</span>';
      var pos = e.resolved_ms / D; if (pos - lastPos < 0.045 && !lastAlt) { m.classList.add('alt'); lastAlt = true; } else { lastAlt = false; } lastPos = pos;
      m.title = e.expects + ' · ' + e.outcome; mk.appendChild(m);
    });
    var step = window.innerWidth < 700 ? 20 : 10;
    for (var s = step; s <= D / 1000; s += step) { var sp = document.createElement('span'); sp.style.left = (s * 1000 / D * 100) + '%'; sp.textContent = s + ' s'; ax.appendChild(sp); }
    if (aud) { stop(); }
    aud = $(lang === 'zh' ? 'aud-zh' : 'aud-en');
    pos = 0; aud.currentTime = 0; active = -2; setIcon(false); render(0);
  }
  function setIcon(playing) {
    $('play-icon').innerHTML = playing ? '<path d="M6 4h4v16H6zM14 4h4v16h-4z"/>' : '<path d="M7 4.5v15l13-7.5z"/>';
    $('play').setAttribute('aria-label', playing ? T[lang].pause : T[lang].play);
  }
  function render(ms) {
    var tl = $('tl'), lane = $('lane-u'); var D = ep.sim_ms, t = T[lang];
    var x = lane.offsetLeft + lane.offsetWidth * Math.min(1, ms / D);
    tl.setAttribute('aria-valuemax', Math.ceil(D / 1000));
    tl.setAttribute('aria-valuenow', Math.floor(ms / 1000));
    $('head').style.left = x + 'px';
    var cu = null, ca = null;
    ep.turns.forEach(function (tu) { if (tu.t0 <= ms && ms < tu.t1) { if (tu.role === 'user') cu = tu; else ca = tu; } });
    setNow('now-u', cu); setNow('now-a', ca);
    $('now-u-who').textContent = t.user + (cu && cu.kind ? ' · ' + (cu.kind === 'aside' ? t.aside : cu.kind === 'noise' ? t.noise : t.bc) : '');
    $('now-u-note').textContent = cu && cu.note ? cu.note : '';
    document.querySelectorAll('#tl .seg').forEach(function (d) { var tu = ep.turns[+d.dataset.i]; d.classList.toggle('on', tu.t0 <= ms && ms < tu.t1); });
    var last = -1; ep.events.forEach(function (e, i) { if (e.resolved_ms <= ms) last = i; });
    if (last !== active) { active = last; var e = ep.events[last];
      $('verdict').innerHTML = !e ? t.idle : (t[e.expects] ? t[e.expects](e) : t.respond(e)); }
  }
  function setNow(id, tu) {
    var p = $(id);
    if (tu) { p.textContent = tu.text || (tu.label ? (lang === 'zh' ? '（' + tu.label + '）' : '(' + tu.label + ')') : '—'); p.className = tu.text ? '' : 'empty'; }
    else { p.textContent = '—'; p.className = 'empty'; }
  }
  // The timeline runs on its own clock and follows the audio while the audio is
  // actually advancing, so a stalled or blocked audio element never freezes it.
  var playing = false, pos = 0, t0 = 0, lastAud = -1;
  function now() { return performance.now(); }
  function loop() {
    var ms = now() - t0;
    if (!aud.paused && aud.readyState >= 3 && aud.currentTime !== lastAud) {
      lastAud = aud.currentTime; ms = aud.currentTime * 1000; t0 = now() - ms;
    } else if (aud.paused && ms < aud.duration * 1000 - 50) {
      var pr = aud.play(); if (pr && pr.catch) pr.catch(function () {});
    }
    pos = Math.min(ms, ep.sim_ms); render(pos);
    if (pos >= ep.sim_ms) { stop(); pos = 0; return; }
    raf = requestAnimationFrame(loop);
  }
  function start() {
    if (pos >= ep.sim_ms) pos = 0;
    playing = true; t0 = now() - pos; lastAud = -1;
    try { aud.currentTime = pos / 1000; } catch (e) {}
    var pr = aud.play(); if (pr && pr.catch) pr.catch(function () {});
    setIcon(true); cancelAnimationFrame(raf); raf = requestAnimationFrame(loop);
  }
  function stop() { playing = false; cancelAnimationFrame(raf); aud.pause(); setIcon(false); }
  document.querySelector('#film').addEventListener('play', stop);
  document.querySelector('#cinema').addEventListener('opening', stop);
  $('tl').addEventListener('keydown', function (event) {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    var target = event.key === 'Home' ? 0 : event.key === 'End' ? ep.sim_ms
      : pos + (event.key === 'ArrowRight' ? 5000 : -5000);
    seek(Math.max(0, Math.min(ep.sim_ms, target)));
  });
  $('play').addEventListener('click', function () { if (playing) stop(); else start(); });
  $('tl').addEventListener('click', function (ev) {
    var lane = $('lane-u').getBoundingClientRect(); var f = (ev.clientX - lane.left) / lane.width;
    if (f >= 0 && f <= 1) seek(f * ep.sim_ms);
  });
  function seek(ms) {
    pos = ms; t0 = now() - ms; lastAud = -1;
    try { aud.currentTime = ms / 1000; } catch (e) {}
    render(ms);
  }
  window.addEventListener('resize', function () { render(pos); });

  function setLang(l) {
    if (l !== 'en' && l !== 'zh') l = 'en';
    lang = l; root.setAttribute('data-lang', l); root.setAttribute('lang', l === 'zh' ? 'zh-CN' : 'en');
    document.querySelectorAll('[data-set-lang]').forEach(function (b) { b.setAttribute('aria-pressed', String(b.getAttribute('data-set-lang') === l)); });
    try { localStorage.setItem('ig-lang', l); } catch (e) {}
    build();
  }
  document.querySelectorAll('[data-set-lang]').forEach(function (b) { b.addEventListener('click', function () { setLang(b.getAttribute('data-set-lang')); }); });
  document.querySelectorAll('[data-copy]').forEach(function (b) {
    b.addEventListener('click', function () {
      var el = $(b.getAttribute('data-copy')); var txt = el.textContent;
      var done = function () { var o = b.innerHTML; b.textContent = lang === 'zh' ? '已复制' : 'Copied'; setTimeout(function () { b.innerHTML = o; }, 1400); };
      try { navigator.clipboard.writeText(txt).then(done, function () { selectText(el); }); } catch (e) { selectText(el); }
    });
  });
  function selectText(el) { var r = document.createRange(); r.selectNodeContents(el); var s = getSelection(); s.removeAllRanges(); s.addRange(r); }
  var saved = null; try { saved = localStorage.getItem('ig-lang'); } catch (e) {}
  var h = (location.hash || '').slice(1);
  setLang(h === 'zh' || h === 'en' ? h : saved || ((navigator.language || '').toLowerCase().indexOf('zh') === 0 ? 'zh' : 'en'));
})();
