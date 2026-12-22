// Chapter links select a time in the same file. The raw MP4 links still work without JS.
(() => {
  const dialog = document.querySelector('#cinema');
  const video = document.querySelector('#film');
  const links = [...document.querySelectorAll('a[data-film]')];
  const jumps = dialog.querySelector('.jumps');
  const active = () => links.find(link => link.dataset.film === location.hash.slice(1));
  const time = link => Number(link.dataset.time);
  let pending, current, returnURL;

  function highlight(link) {
    if (current === link) return;
    current = link;
    for (const button of jumps.children) {
      button.setAttribute('aria-current', String(button.dataset.film === link.dataset.film));
    }
  }
  function setStart() {
    if (!pending) return;
    video.currentTime = time(pending);
    pending = undefined;
  }
  function openFilm(link, play) {
    if (!dialog.open) {
      returnURL = active() ? location.pathname + location.search : location.href;
      dialog.dispatchEvent(new Event('opening'));
      dialog.showModal();
    }
    highlight(link);
    pending = link;
    if (video.readyState >= 1) setStart();
    else if (video.preload === 'none') {
      video.preload = 'metadata';
      video.load();
    }
    if (play) {
      history.replaceState(null, '', '#' + link.dataset.film);
      // If the browser blocks playback, leave the native controls available.
      video.play().catch(() => {});
    }
  }
  video.addEventListener('loadedmetadata', setStart);
  video.addEventListener('timeupdate', () => {
    if (!pending && dialog.open) highlight(links.filter(link => time(link) <= video.currentTime + .01).pop());
  });
  for (const link of links) {
    const button = document.createElement('button');
    button.dataset.film = link.dataset.film;
    button.innerHTML = link.querySelector('strong')?.innerHTML ||
      '<span lang="en">From start</span><span lang="zh">从头播放</span>';
    button.addEventListener('click', () => openFilm(link, true));
    jumps.append(button);
    link.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || !dialog.showModal) return;
      event.preventDefault();
      openFilm(link, true);
    });
  }
  dialog.addEventListener('close', () => {
    video.pause();
    pending = undefined;
    if (active()) history.replaceState(null, '', returnURL);
  });
  dialog.querySelector('#close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
  function fromAddress() {
    if (active() && dialog.showModal) openFilm(active(), false);
    else if (dialog.open) dialog.close();
  }
  window.addEventListener('hashchange', fromAddress);
  fromAddress();

  // The bar boundaries come from turns[].{start_time,end_time} in the two minimal runs.
  const timing = document.querySelector('.timing');
  const switches = timing.querySelectorAll('[data-policy]');
  for (const button of switches) {
    button.addEventListener('click', () => {
      timing.classList.toggle('continue', button.dataset.policy === 'continue');
      for (const item of switches) item.setAttribute('aria-pressed', String(item === button));
    });
  }
})();
