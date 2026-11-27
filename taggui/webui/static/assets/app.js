const byId = (id) => document.getElementById(id);
const state = {
  settings: null,
  folder: '',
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
const captionInput = byId('caption');

async function api(path, options = {}) {
  const {method = 'GET', body} = options;
  const response = await fetch('/api/' + path, {
    method,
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
  return new URLSearchParams({root: byId('root').value, path, ...extra});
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
  return path.split('/').at(-1);
}

function setJobControls() {
  const busy = state.submitting || activeStates.includes(state.job?.status);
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

async function loadFolder(folder, preserve = false) {
  const request = ++state.listingRequest;
  const root = byId('root');
  state.folder = folder;
  if (!preserve) {
    state.listing = null;
    state.selected.clear();
    state.shownTags = 60;
    state.page = 0;
    byId('folders').replaceChildren();
    updateFilter();
  }
  byId('up').disabled = !folder;
  const rootName = root.selectedOptions[0].textContent;
  byId('location').textContent = folder ? rootName + ' / ' + folder : rootName;
  byId('folder-title').textContent = folder ? leaf(folder) : 'Images';
  byId('folder-status').textContent = 'Loading folder…';
  try {
    const listing = await api('folder?' + query(folder, {recursive: byId('recursive').checked}));
    if (request !== state.listingRequest) return;
    state.listing = listing;
    const available = new Set(listing.images.map(({path}) => path));
    for (const path of state.selected) {
      if (!available.has(path)) state.selected.delete(path);
    }
    const folders = byId('folders');
    folders.replaceChildren();
    for (const name of listing.folders) {
      appendItem(folders, button(name, () => loadFolder(folder ? folder + '/' + name : name)));
    }
    updateFilter();
  } catch (error) {
    if (request === state.listingRequest) byId('folder-status').textContent = error.message;
  }
}

function mayLeaveCaption() {
  if (state.current?.saving) return false;
  const dirty = state.current?.revision != null && captionInput.value !== state.current.original;
  return !dirty || window.confirm('Discard unsaved caption changes?');
}

async function openViewer(path) {
  if (!mayLeaveCaption()) return;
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
  if (activeStates.includes(previous?.status) && !activeStates.includes(job.status)) {
    loadFolder(state.folder, true);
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
      body: {root: Number(byId('root').value), folder: state.folder,
        recursive: byId('recursive').checked, images: selection, settings},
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

async function connect() {
  const settings = await api('settings');
  state.settings = settings;
  for (const {id, name} of settings.roots) byId('root').add(new Option(name, id));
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
  if (settings.roots.length) loadFolder('');
  pollJob();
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

byId('root').addEventListener('change', () => loadFolder(''));
byId('up').addEventListener('click', () => loadFolder(state.folder.split('/').slice(0, -1).join('/')));
byId('recursive').addEventListener('change', () => loadFolder(state.folder));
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
