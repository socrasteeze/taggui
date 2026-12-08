const byId = (id) => document.getElementById(id);
const state = {
  settings: null,
  folder: null,
  root: null,
  relative: '',
  recursive: false,
  opening: false,
  listing: null,
  filtered: [],
  selected: new Set(),
  page: 0,
  shownTags: 60,
  listingRequest: 0,
  viewerRequest: 0,
  current: null,
  job: null,
  jobErrors: 0,
  jobPreviews: 0,
  jobLog: [],
  submitting: false,
};
const pageSize = 48;
const activeStates = ['loading', 'running', 'canceling'];
const jobForm = byId('job-form');
const captionPreset = byId('caption-preset');
const captionInput = byId('caption');
const picker = {
  dialog: byId('folder-picker'), listing: null, back: [], request: 0, session: 0,
  loading: false, saving: false, drives: [], history: {pinned: [], recent: []},
};
const pickerPath = byId('picker-path');

async function api(path, options = {}) {
  const {method = 'GET', body, signal} = options;
  const response = await fetch('/api/' + path, {
    method,
    signal,
    cache: 'no-store',
    credentials: 'same-origin',
    headers: body === undefined ? {} : {'Content-Type': 'application/json'},
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const detail = Array.isArray(data.detail)
      ? data.detail.map((item) => item.msg).join(' ')
      : data.detail;
    const error = new Error(detail || 'The request failed.');
    error.status = response.status;
    throw error;
  }
  return response.status === 204 ? null : response.json();
}

function query(path, extra = {}) {
  return new URLSearchParams({root: state.root, path, ...extra});
}

function button(text, action) {
  const control = document.createElement('button');
  control.type = 'button';
  control.textContent = text;
  control.addEventListener('click', action);
  return control;
}

function appendItem(list, control) {
  const item = document.createElement('li');
  item.append(control);
  list.append(item);
}

function leaf(path) {
  return path.split(/[\\/]+/).filter(Boolean).at(-1) || path;
}

function setJobControls() {
  const busy = state.opening || state.submitting || activeStates.includes(state.job?.status);
  byId('run-selected').disabled = busy || !state.listing || !state.selected.size;
  byId('run-all').disabled = busy || !state.listing?.images.length;
  byId('cancel-job').disabled = !['loading', 'running'].includes(state.job?.status);
}

function renderSelection() {
  const total = state.listing?.images.length ?? 0;
  const selected = state.selected.size;
  const unreadable = state.listing?.unreadable ?? 0;
  const counts = [state.filtered.length + ' of ' + total + ' images', selected + ' selected'];
  if (unreadable) counts.push(unreadable + ' unreadable captions');
  byId('folder-status').textContent = counts.join(' · ');
  byId('clear-selection').disabled = !selected;
  setJobControls();
}

function renderCounts() {
  const list = byId('tags');
  list.replaceChildren();
  const counts = new Map();
  for (const {tags} of state.listing?.images ?? []) {
    for (const tag of tags) {
      const key = tag.toLowerCase();
      const entry = counts.get(key) ?? {tag, count: 0};
      entry.count += 1;
      counts.set(key, entry);
    }
  }
  const ranked = [...counts.values()].sort(
    (a, b) => b.count - a.count || a.tag.localeCompare(b.tag),
  );
  const chosen = byId('match').value === 'exact'
    ? byId('search').value.trim().toLowerCase() : null;
  for (const {tag, count} of ranked.slice(0, state.shownTags)) {
    const control = button(tag, () => {
      byId('match').value = 'exact';
      byId('search').value = tag.toLowerCase() === chosen ? '' : tag;
      updateFilter(true);
      const replacement = [...list.querySelectorAll('button')].find(
        (item) => item.dataset.tag === tag,
      );
      replacement?.focus({preventScroll: true});
    });
    control.dataset.tag = tag;
    control.setAttribute('aria-pressed', String(tag.toLowerCase() === chosen));
    const countLabel = document.createElement('span');
    countLabel.textContent = count;
    control.append(countLabel);
    appendItem(list, control);
  }
  byId('tag-count').textContent = ranked.length || '';
  byId('more-tags').hidden = ranked.length <= state.shownTags;
}

function renderGrid() {
  const grid = byId('grid');
  const limit = Math.max(Math.ceil(state.filtered.length / pageSize), 1);
  state.page = Math.min(state.page, limit - 1);
  grid.replaceChildren();
  for (const {path} of state.filtered.slice(state.page * pageSize, (state.page + 1) * pageSize)) {
    const tile = document.createElement('article');
    tile.className = 'tile';
    tile.dataset.selected = String(state.selected.has(path));
    const open = button('', () => openViewer(path));
    open.setAttribute('aria-label', 'Open ' + path);
    const image = document.createElement('img');
    image.loading = 'lazy';
    image.decoding = 'async';
    image.alt = '';
    image.src = '/api/image?' + query(path, {thumbnail: true});
    open.append(image);
    const footer = document.createElement('div');
    footer.className = 'tile-footer';
    const select = document.createElement('input');
    select.type = 'checkbox';
    select.checked = state.selected.has(path);
    select.setAttribute('aria-label', 'Select ' + path);
    select.addEventListener('change', () => {
      if (select.checked) state.selected.add(path);
      else state.selected.delete(path);
      tile.dataset.selected = String(select.checked);
      renderSelection();
    });
    const name = document.createElement('span');
    name.textContent = leaf(path);
    name.title = path;
    footer.append(select, name);
    tile.append(open, footer);
    grid.append(tile);
  }
  byId('pager').hidden = limit <= 1;
  byId('page-number').textContent = (state.page + 1) + ' / ' + limit;
  byId('prev-page').disabled = state.page === 0;
  byId('next-page').disabled = state.page === limit - 1;
  renderSelection();
}

function updateFilter(resetPage = false) {
  const term = byId('search').value.toLowerCase().trim();
  const exact = byId('match').value === 'exact';
  const images = state.listing?.images ?? [];
  state.filtered = term ? images.filter(({tags}) => {
    if (exact) return tags.some((tag) => tag.toLowerCase() === term);
    return tags.join(state.settings.separator).toLowerCase().includes(term);
  }) : images;
  if (resetPage) state.page = 0;
  renderGrid();
  renderCounts();
}

async function loadFolder(folder, recursive, {remember = true, preserve = false} = {}) {
  const request = ++state.listingRequest;
  state.opening = !preserve;
  setJobControls();
  updatePickerControls();
  if (!preserve) byId('folder-status').textContent = 'Opening folder…';
  try {
    const listing = remember
      ? await api('folder', {method: 'POST', body: {path: folder, recursive}})
      : await api('folder?' + new URLSearchParams({path: folder, recursive}));
    if (request !== state.listingRequest) return;
    state.folder = listing.path;
    state.root = listing.root;
    state.relative = listing.relative;
    state.recursive = recursive;
    state.listing = listing;
    if (!preserve) {
      state.selected.clear();
      state.shownTags = 60;
      state.page = 0;
    }
    const available = new Set(listing.images.map(({path}) => path));
    for (const path of state.selected) {
      if (!available.has(path)) state.selected.delete(path);
    }
    byId('location').textContent = listing.path;
    byId('folder-title').textContent = leaf(listing.path);
    updateFilter();
  } catch (error) {
    if (request !== state.listingRequest) return;
    if (state.listing && !preserve) renderSelection();
    else byId('folder-status').textContent = error.message;
    throw error;
  } finally {
    if (request === state.listingRequest) {
      state.opening = false;
      setJobControls();
      updatePickerControls();
    }
  }
}

function pickerStatus(message = '') {
  byId('picker-status').textContent = message;
}

function updatePickerControls() {
  const path = picker.listing?.path;
  const pin = byId('picker-pin');
  const pinned = picker.history.pinned.includes(path);
  byId('picker-back').disabled = !picker.back.length;
  byId('picker-up').disabled = !path;
  byId('open-folder').disabled = !path || picker.loading || state.opening;
  pin.hidden = !path;
  pin.disabled = picker.loading || picker.saving;
  pin.textContent = pinned ? 'Unpin' : 'Pin';
  pin.setAttribute('aria-label', pinned ? 'Unpin Folder' : 'Pin Folder');
  byId('clear-recent').disabled = picker.saving;
}

function renderPickerHistory() {
  for (const name of ['pinned', 'recent']) {
    const list = byId(name + '-folders');
    list.replaceChildren();
    const paths = picker.history[name];
    byId(name + '-section').hidden = !paths.length;
    for (const path of paths) {
      const open = button('', () => openPickerFolder(path));
      open.title = path;
      open.setAttribute('aria-label', 'Open ' + path);
      const title = document.createElement('span');
      title.textContent = leaf(path);
      const description = document.createElement('small');
      description.textContent = path;
      open.append(title, description);
      const item = document.createElement('li');
      item.append(open);
      if (name === 'pinned') {
        const unpin = button('×', () => setPin(path, false));
        unpin.setAttribute('aria-label', 'Unpin ' + path);
        unpin.title = 'Unpin ' + leaf(path);
        item.append(unpin);
      }
      list.append(item);
    }
  }
  updatePickerControls();
}

function renderPicker() {
  const {listing} = picker;
  const roots = byId('picker-roots');
  const folders = byId('picker-folders');
  const crumbs = byId('picker-crumbs');
  roots.hidden = !!listing;
  folders.hidden = !listing;
  crumbs.hidden = !listing;
  roots.replaceChildren();
  if (!listing) {
    for (const {name, path} of picker.drives) {
      const drive = button(name, () => browseFolder(path));
      drive.title = path;
      appendItem(roots, drive);
    }
  }
  crumbs.replaceChildren();
  for (const {name, path} of listing?.breadcrumbs ?? []) {
    const crumb = button(name, () => browseFolder(path));
    crumb.title = path;
    if (path === listing.path) crumb.setAttribute('aria-current', 'location');
    crumbs.append(crumb);
  }
  crumbs.scrollLeft = crumbs.scrollWidth;
  folders.replaceChildren();
  for (const entry of listing?.folders ?? []) {
    const row = button('', () => browseFolder(entry.path));
    const name = document.createElement('span');
    name.textContent = entry.name;
    const count = document.createElement('small');
    if (entry.image_count !== null) {
      const unit = entry.image_count === 1 && !entry.image_count_partial ? ' image' : ' images';
      count.textContent = entry.image_count + (entry.image_count_partial ? '+' : '') + unit;
    }
    const hint = document.createElement('span');
    hint.setAttribute('aria-hidden', 'true');
    hint.textContent = entry.has_subfolders === false ? '' : '›';
    row.append(name, count, hint);
    appendItem(folders, row);
  }
  updatePickerControls();
}

async function browseFolder(path = '', mode = 'push') {
  const request = ++picker.request;
  const previous = picker.listing?.path ?? '';
  const draft = pickerPath.value;
  picker.controller?.abort();
  const controller = new AbortController();
  picker.controller = controller;
  picker.loading = !!path;
  pickerStatus(path ? 'Loading folders…' : '');
  updatePickerControls();
  try {
    const listing = path
      ? await api('browse?' + new URLSearchParams({path}), {signal: controller.signal}) : null;
    if (request !== picker.request) return;
    const current = listing?.path ?? '';
    if (mode === 'back') picker.back.pop();
    if (mode === 'push' && current !== previous) picker.back.push(previous);
    picker.listing = listing;
    if (pickerPath.value === draft) pickerPath.value = current;
    const movedFocus = document.activeElement?.closest('#picker-crumbs, #picker-roots, #picker-folders');
    renderPicker();
    byId('picker-content').scrollTop = 0;
    if (movedFocus) {
      (byId('picker-crumbs').lastElementChild ?? byId('picker-drives')).focus({preventScroll: true});
    }
    pickerStatus(listing?.truncated ? 'This folder list is limited. Enter a path to reach other folders.' :
      listing && !listing.folders.length ? 'No subfolders here.' : '');
  } catch (error) {
    if (request === picker.request) pickerStatus(error.message);
  } finally {
    if (request === picker.request) {
      picker.loading = false;
      updatePickerControls();
    }
  }
}

function showPicker(message = '') {
  if (picker.dialog.open) return;
  const session = ++picker.session;
  picker.listing = null;
  picker.back = [];
  picker.loading = false;
  pickerPath.value = '';
  byId('recursive').checked = state.recursive;
  picker.dialog.showModal();
  resizePicker();
  byId('picker-content').scrollTop = 0;
  renderPicker();
  renderPickerHistory();
  if (state.folder) browseFolder(state.folder, 'initial');
  else pickerStatus(message);
  api('drives').then((drives) => {
    if (session !== picker.session) return;
    picker.drives = drives;
    if (!picker.listing) renderPicker();
    if (!drives.length && !picker.listing) pickerStatus('No drives are available.');
  }).catch((error) => { if (session === picker.session) pickerStatus(error.message); });
  api('folder-history').then((history) => {
    if (session !== picker.session) return;
    picker.history = history;
    renderPickerHistory();
  }).catch((error) => { if (session === picker.session) pickerStatus(error.message); });
}

function resizePicker() {
  const viewport = window.visualViewport;
  if (!picker.dialog.open || !viewport || viewport.scale !== 1) return;
  picker.dialog.style.setProperty('--picker-height', `${Math.round(viewport.height)}px`);
  picker.dialog.style.setProperty('--picker-top', `${Math.round(viewport.offsetTop)}px`);
}

async function openPickerFolder(path) {
  if (state.opening) return;
  const session = picker.session;
  picker.request += 1;
  picker.controller?.abort();
  picker.loading = false;
  pickerStatus('Opening folder…');
  try {
    await loadFolder(path, byId('recursive').checked);
    if (session === picker.session) picker.dialog.close();
  } catch (error) {
    if (session === picker.session) pickerStatus(error.message);
  }
}

async function changeHistory(endpoint, options) {
  if (picker.saving) return;
  const session = picker.session;
  picker.saving = true;
  updatePickerControls();
  try {
    picker.history = await api(endpoint, options);
    if (picker.dialog.open) renderPickerHistory();
  } catch (error) {
    if (session === picker.session) pickerStatus(error.message);
  } finally {
    picker.saving = false;
    updatePickerControls();
  }
}

function setPin(path, pinned) {
  return pinned ? changeHistory('pins', {method: 'PUT', body: {path}}) :
    changeHistory('pins?' + new URLSearchParams({path}), {method: 'DELETE'});
}

function mayLeaveCaption() {
  if (state.current?.saving) return false;
  const dirty = state.current?.revision != null && captionInput.value !== state.current.original;
  return !dirty || window.confirm('Discard unsaved caption changes?');
}

async function openViewer(path) {
  if (state.opening || !mayLeaveCaption()) return;
  const request = ++state.viewerRequest;
  state.current = {path, revision: null, original: ''};
  byId('library').hidden = true;
  byId('viewer').hidden = false;
  byId('image-title').textContent = path;
  byId('back').focus({preventScroll: true});
  window.scrollTo(0, 0);
  const preview = byId('preview');
  preview.alt = 'Preview of ' + leaf(path);
  preview.src = '/api/image?' + query(path);
  const index = state.filtered.findIndex((entry) => entry.path === path);
  byId('previous-image').disabled = index <= 0;
  byId('next-image').disabled = index < 0 || index + 1 >= state.filtered.length;
  captionInput.value = '';
  captionInput.disabled = true;
  byId('save').disabled = true;
  byId('caption-status').textContent = 'Loading caption…';
  try {
    const data = await api('caption?' + query(path));
    if (request !== state.viewerRequest) return;
    state.current.revision = data.revision;
    state.current.original = data.text;
    captionInput.value = data.text;
    captionInput.disabled = false;
    byId('caption-status').textContent = '';
  } catch (error) {
    if (request === state.viewerRequest) byId('caption-status').textContent = error.message;
  }
}

function moveViewer(step) {
  const index = state.filtered.findIndex(({path}) => path === state.current.path);
  const neighbor = state.filtered[index + step];
  if (neighbor) openViewer(neighbor.path);
}

byId('caption-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const current = state.current;
  if (!current?.revision || current.saving) return;
  current.saving = true;
  byId('save').disabled = true;
  captionInput.disabled = true;
  try {
    const result = await api('caption?' + query(current.path), {
      method: 'PUT', body: {text: captionInput.value, revision: current.revision},
    });
    current.revision = result.revision;
    current.original = result.text;
    captionInput.value = result.text;
    byId('caption-status').textContent = 'Caption saved.';
    const entry = state.listing?.images.find(({path}) => path === current.path);
    if (entry) {
      entry.tags = result.text.split(state.settings.separator).map((tag) => tag.trim()).filter(Boolean);
    }
  } catch (error) {
    byId('caption-status').textContent = error.message;
  } finally {
    current.saving = false;
    captionInput.disabled = false;
    byId('save').disabled = captionInput.value === current.original;
  }
});

function renderJob(job) {
  const previous = state.job;
  if (previous?.id !== job?.id) {
    state.jobErrors = 0;
    state.jobPreviews = 0;
    state.jobLog = [];
  }
  state.job = job;
  setJobControls();
  if (!job) return;
  for (const {path, message} of job.errors) state.jobLog.push((path ?? 'Setup') + '\n' + message);
  for (const {path, caption} of job.previews) state.jobLog.push(path + '\n' + caption);
  state.jobErrors += job.errors.length;
  state.jobPreviews += job.previews.length;
  const progress = byId('job-progress');
  progress.hidden = false;
  progress.max = job.total;
  progress.value = job.processed;
  const title = {
    loading: 'Loading Model', running: 'Running', canceling: 'Canceling',
    completed: 'Complete', canceled: 'Canceled', failed: 'Failed',
  }[job.status];
  byId('job-indicator').textContent = title;
  byId('job-status').textContent =
    title + ' · ' + job.processed + ' / ' + job.total + ' · ' + state.jobErrors + ' errors';
  byId('job-log-label').hidden = !state.jobLog.length;
  if (job.errors.length || job.previews.length || previous?.id !== job.id) {
    byId('job-log').value = state.jobLog.join('\n\n');
  }
  if (activeStates.includes(previous?.status) && !activeStates.includes(job.status) &&
      state.folder && !state.opening) {
    loadFolder(state.folder, state.recursive, {remember: false, preserve: true}).catch(() => {});
  }
}

async function pollJob() {
  let interval = 4000;
  try {
    if (!state.submitting) {
      const jobId = state.job?.id;
      const offsets = new URLSearchParams({errors: state.jobErrors, previews: state.jobPreviews});
      let job = await api('jobs?' + offsets);
      if (job && job.id !== jobId && (state.jobErrors || state.jobPreviews)) job = await api('jobs');
      if (!state.submitting && jobId === state.job?.id) renderJob(job);
      if (activeStates.includes(job?.status)) interval = 900;
    }
  } catch (error) {
    byId('job-status').textContent = error.message;
  } finally {
    window.setTimeout(pollJob, interval);
  }
}

function settingsFrom(container) {
  const settings = {};
  for (const input of container.querySelectorAll('input, select, textarea')) {
    if (!input.name) continue;
    const value = input.type === 'checkbox' ? input.checked
      : input.type === 'number' ? input.valueAsNumber : input.value;
    settings[input.name] = value;
  }
  return settings;
}

jobForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (state.submitting || activeStates.includes(state.job?.status)) return;
  const selection = event.submitter?.value === 'all' ? null : [...state.selected];
  if (!state.listing?.images.length || selection?.length === 0) return;
  const settings = settingsFrom(jobForm);
  for (const [key, id] of [['generation_parameters', 'generation'], ['wd_tagger_settings', 'tagger-settings']]) {
    settings[key] = settingsFrom(byId(id));
    for (const name of Object.keys(settings[key])) delete settings[name];
  }
  state.submitting = true;
  setJobControls();
  byId('job-status').textContent = 'Starting job…';
  try {
    const job = await api('jobs', {
      method: 'POST',
      body: {root: state.root, folder: state.relative,
        recursive: state.recursive, images: selection, settings},
    });
    renderJob(job);
  } catch (error) {
    byId('job-status').textContent = error.message;
  } finally {
    state.submitting = false;
    setJobControls();
  }
});

byId('cancel-job').addEventListener('click', async () => {
  try {
    const id = state.job.id;
    await api('jobs/' + id + '/cancel', {method: 'POST'});
    if (state.job?.id === id && activeStates.includes(state.job.status)) {
      byId('cancel-job').disabled = true;
      byId('job-status').textContent = 'Waiting for the current model call to stop…';
    }
  } catch (error) {
    byId('job-status').textContent = error.message;
  }
});

function modelChanged() {
  const model = state.settings.models.find(({id}) => id === jobForm.elements.model_id.value);
  byId('tagger-panel').hidden = !model?.tagger;
}

function applyCaptionPreset() {
  if (!captionPreset.value) return;
  const {generation_parameters, ...fields} = state.settings.caption_presets[captionPreset.value];
  for (const [name, value] of Object.entries({...fields, ...generation_parameters})) {
    const input = jobForm.elements[name];
    if (input.type === 'checkbox') input.checked = value;
    else input.value = value;
  }
  modelChanged();
}

function updatePresetPrompt() {
  if (!captionPreset.value) return;
  const {hair_mode, glasses_mode, prompt} = jobForm.elements;
  prompt.value = state.settings.caption_prompts[hair_mode.value][glasses_mode.value];
}

async function connect() {
  const settings = await api('settings');
  state.settings = settings;
  for (const name of Object.keys(settings.caption_presets)) captionPreset.add(new Option(name, name));
  const models = jobForm.elements.model_id;
  models.add(new Option('Select Model', ''));
  const groups = ['Recommended', 'Legacy'].map((name) => {
    const group = document.createElement('optgroup');
    group.label = name;
    models.append(group);
    return group;
  });
  for (const {id, legacy} of settings.models) groups[Number(legacy)].append(new Option(id, id));
  for (const position of Object.values(settings.positions)) {
    jobForm.elements.caption_position.add(new Option(position, position));
  }
  for (const device of settings.devices) jobForm.elements.device.add(new Option(device, device));
  byId('separator').textContent = 'Tag separator ' + JSON.stringify(settings.separator) + '.';
  byId('login').hidden = true;
  byId('app').hidden = false;
  byId('sign-out').hidden = false;
  pollJob();
  try {
    const {last_opened: last} = await api('folder-history');
    if (picker.dialog.open || state.folder) return;
    if (last) await loadFolder(last.path, last.recursive, {remember: false});
    else showPicker();
  } catch (error) {
    showPicker(error.message);
  }
}

byId('login-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const input = event.target.elements.token;
  try {
    await api('session', {method: 'POST', body: {token: input.value}});
    input.value = '';
    await connect();
  } catch (error) {
    byId('login-status').textContent = error.message;
  }
});

byId('sign-out').addEventListener('click', async () => {
  if (!mayLeaveCaption()) return;
  try {
    await api('session', {method: 'DELETE'});
    window.location.reload();
  } catch (error) {
    window.alert(error.message);
  }
});

byId('show-folders').addEventListener('click', () => showPicker());
byId('close-picker').addEventListener('click', () => picker.dialog.close());
picker.dialog.addEventListener('close', () => {
  if (picker.dialog.open) return;
  picker.session += 1;
  picker.request += 1;
  picker.controller?.abort();
  byId('show-folders').focus({preventScroll: true});
});
window.visualViewport?.addEventListener('resize', resizePicker);
window.visualViewport?.addEventListener('scroll', resizePicker);
byId('picker-drives').addEventListener('click', () => browseFolder());
byId('picker-up').addEventListener('click', () => browseFolder(picker.listing?.parent ?? ''));
byId('picker-back').addEventListener('click', () => browseFolder(picker.back.at(-1), 'back'));
byId('picker-path-form').addEventListener('submit', (event) => {
  event.preventDefault();
  pickerPath.blur();
  browseFolder(pickerPath.value.trim());
});
byId('picker-paste').addEventListener('click', async () => {
  pickerPath.focus({preventScroll: true});
  pickerPath.select();
  try {
    if (!navigator.clipboard?.readText) throw new Error();
    const path = await navigator.clipboard.readText();
    if (path) pickerPath.value = path;
  } catch {
    pickerStatus('Paste into the folder path field.');
  }
});
byId('picker-pin').addEventListener('click', () => {
  const path = picker.listing.path;
  setPin(path, !picker.history.pinned.includes(path));
});
byId('clear-recent').addEventListener('click', async () => {
  await changeHistory('recent', {method: 'DELETE'});
  if (picker.dialog.open && byId('recent-section').hidden) byId('picker-drives').focus();
});
byId('open-folder').addEventListener('click', () => openPickerFolder(picker.listing.path));
byId('columns').addEventListener('change', (event) => {
  byId('grid').dataset.columns = event.target.value;
  try { localStorage.setItem('taggui-columns', event.target.value); } catch { /* Optional. */ }
});
let searchTimer;
byId('search').addEventListener('input', () => {
  window.clearTimeout(searchTimer);
  searchTimer = window.setTimeout(() => updateFilter(true), 160);
});
byId('match').addEventListener('change', () => updateFilter(true));
byId('clear-selection').addEventListener('click', () => {
  state.selected.clear();
  renderGrid();
});
byId('more-tags').addEventListener('click', () => {
  state.shownTags += 60;
  renderCounts();
});
for (const [id, step] of [['prev-page', -1], ['next-page', 1]]) {
  byId(id).addEventListener('click', () => {
    state.page += step;
    renderGrid();
    byId('grid').scrollIntoView();
  });
}
byId('show-job').addEventListener('click', () => {
  const panel = byId('job-panel');
  panel.open = true;
  panel.querySelector('summary').focus({preventScroll: true});
  panel.scrollIntoView();
});
jobForm.elements.model_id.addEventListener('change', modelChanged);
captionPreset.addEventListener('change', applyCaptionPreset);
jobForm.elements.hair_mode.addEventListener('change', updatePresetPrompt);
jobForm.elements.glasses_mode.addEventListener('change', updatePresetPrompt);
byId('back').addEventListener('click', () => {
  if (!mayLeaveCaption()) return;
  const name = 'Open ' + state.current.path;
  state.viewerRequest += 1;
  state.current = null;
  byId('viewer').hidden = true;
  byId('preview').removeAttribute('src');
  byId('library').hidden = false;
  updateFilter();
  const previous = [...byId('grid').querySelectorAll('button')].find(
    (control) => control.getAttribute('aria-label') === name,
  );
  (previous ?? byId('search')).focus();
});
byId('previous-image').addEventListener('click', () => moveViewer(-1));
byId('next-image').addEventListener('click', () => moveViewer(1));
byId('reload-caption').addEventListener('click', () => openViewer(state.current.path));
captionInput.addEventListener('input', () => {
  byId('save').disabled = captionInput.value === state.current.original;
});

try {
  const columns = localStorage.getItem('taggui-columns');
  if (['2', '3', '4', '5', '6'].includes(columns)) {
    byId('columns').value = columns;
    byId('grid').dataset.columns = columns;
  }
} catch { /* Optional. */ }

connect().catch((error) => {
  byId('login').hidden = false;
  if (error.status !== 401) byId('login-status').textContent = error.message;
});

if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('/sw.js').catch(console.warn);
}
