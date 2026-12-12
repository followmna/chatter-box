const byId = (id) => document.getElementById(id);
const voiceForm = byId('voice-form');
const speechForm = byId('speech-form');
const voiceMessage = byId('voice-message');
const speechMessage = byId('speech-message');
const fileInput = byId('voice-file');
const dropZone = byId('drop-zone');
const voiceSearch = byId('voice-search');
const voiceName = byId('voice-name');
const script = byId('script');
const generate = byId('generate');
const language = byId('language');
const reference = byId('reference-player');
const resultPlayer = byId('output-player');
const removeVoice = byId('remove-voice');
const waveform = byId('waveform');
const seek = byId('seek');
const adapterChoice = byId('adapter-choice');
const trainingMessage = byId('training-message');
const recordingRows = byId('recording-rows');
const trainingRecords = byId('training-recordings');
const datasetReview = byId('dataset-review');
const trainingStartForm = byId('training-start-form');
const samples = {
  en: 'Every great story starts with a voice. This is a short preview from Chatter Box Studio.',
  hi: 'हर अच्छी कहानी एक आवाज़ से शुरू होती है। यह चैटर बॉक्स स्टूडियो का एक छोटा सा नमूना है।',
};
const recordingSittings = [
  { title: 'Natural narration (English)', language: 'en', text: `Good morning, and welcome back. Today we are going to look at a story that sounds simple at first, but the more closely you examine it, the more interesting it becomes. Every big change begins with a small decision, and sometimes that decision is made by one person who simply refuses to give up.\n\nThink about how people learn. Nobody becomes skilled overnight. You practise, you make mistakes, you correct them, and slowly the difficult thing becomes easy. That is true in sport, in business, in technology, and in everyday life. The secret is not talent alone. The secret is showing up again tomorrow.\n\nWhen we tell a story, the facts matter, but the order matters too. Start with the question. Then show the problem. Then reveal what changed, and only at the end explain why it matters. If you respect the viewer's time, the viewer will respect your work.\n\nHere is something I have learned: clear words beat complicated words. If an idea is strong, you can explain it simply. If you need ten difficult sentences to hide one weak idea, the idea probably needs more work. Simplicity is not the opposite of intelligence. Simplicity is intelligence, organised.` },
  { title: 'Cricket and sport (English)', language: 'en', text: `What a match that was. The pressure was enormous, the crowd was on its feet, and every single ball felt like it could change the result. The captain stayed calm, trusted his plan, and waited for the right moment to attack.\n\nIn the final over, the bowler ran in, the batsman stepped across, and the ball flew over the boundary for six. The stadium erupted. It was not just a shot; it was a statement. Under pressure, great players do not panic. They breathe, they watch the ball, and they commit fully to the decision they have made.\n\nSport teaches us about timing. Attack too early and you waste your strength. Wait too long and the opportunity disappears. The best performers read the moment. They know when to defend, when to rotate the strike, and when to take the risk that wins the game.\n\nThe scoreboard tells one story, but character tells another. Anyone can smile when things are going well. The real test comes after a failure, when you must walk back out, face the same challenge, and believe that this time you will handle it better.` },
  { title: 'Technology and ideas (English)', language: 'en', text: `Artificial intelligence is changing how we create. A few years ago, making a video meant cameras, editing software, and hours of manual work. Today, a person with a good idea can write a script, generate visuals, add a voice, and publish to the whole world from one laptop.\n\nBut tools are not the same as judgement. The tool can produce a hundred options; a human still has to choose the right one. The tool can move fast; a human still has to ask, is this true, is this fair, and is this worth someone's attention?\n\nThe future will belong to people who combine both. Learn the technology, yes. Automate the boring parts, absolutely. But keep your taste, keep your curiosity, and keep asking better questions. That combination is very hard to replace.` },
  { title: 'Hindi · natural delivery', language: 'hi', text: `नमस्ते दोस्तों, आज हम एक ऐसी कहानी की बात करेंगे जो हमें यह सिखाती है कि सफलता एक दिन में नहीं मिलती। सफलता धीरे-धीरे आती है, रोज़ की मेहनत से, रोज़ के अभ्यास से, और रोज़ खुद को थोड़ा बेहतर बनाने से।\n\nजब कोई इंसान अपने काम को दिल से करता है, तो लोग उस काम में उसकी ईमानदारी महसूस करते हैं। तकनीक बदलती रहती है, साधन बदलते रहते हैं, लेकिन अच्छी कहानी और सच्ची बात हमेशा लोगों के दिल तक पहुँचती है।\n\nक्रिकेट हो या ज़िंदगी, दबाव के समय शांत रहना सबसे बड़ी ताक़त है। जो खिलाड़ी घबराता नहीं, वही सही समय पर सही फैसला लेता है। हार से डरना नहीं चाहिए, क्योंकि हार हमें वह सिखाती है जो जीत कभी नहीं सिखा सकती।\n\nआज के समय में हर किसी के पास मोबाइल है, हर कोई वीडियो बना सकता है। लेकिन सवाल यह है कि आप कहना क्या चाहते हैं? अगर आपकी बात में दम है, अगर आपकी कहानी में जान है, तो लोग ज़रूर सुनेंगे।` },
  { title: 'Natural mix · English + Hindi', language: 'en', text: `So friends, aaj ki video mein hum ek bahut interesting baat samjhenge. Dekho, problem yeh nahi hai ki tools kam hain. Problem yeh hai ki hum aksar shuru hi nahi karte. We keep waiting for the perfect time, and the perfect time never comes.\n\nAgar aap roz sirf ek ghanta apne kaam ko dein, toh ek saal mein aap khud hairaan ho jaayenge ki kitna badlav aa gaya. Small steps, every single day. Yahi asli secret hai, aur yahi sabse mushkil bhi hai, kyunki ismein patience chahiye.\n\nLet me give you an example. Ek chhota sa creator, bina badi team ke, bina bade budget ke, sirf achhi kahani aur lagataar mehnat se lakhon logon tak pahunch sakta hai. Technology has levelled the field. Ab jeet usi ki hogi jiske paas sabse saaf soch aur sabse mazboot iraada hoga.` },
  { title: 'Numbers, questions, everyday sentences', language: 'en', text: `Read these slowly and clearly. One, two, three, four, five, six, seven, eight, nine, ten. Eleven, twelve, twenty, thirty, forty, fifty, sixty, seventy, eighty, ninety, one hundred. Two hundred and fifty. One thousand. Ten thousand. One lakh. One million.\n\nThe meeting is at nine thirty in the morning on Monday the fifteenth of December. The price is forty-nine pounds and ninety-nine pence. The video is three minutes and forty-five seconds long. The temperature today is twelve degrees, and tomorrow it may rise to eighteen.\n\nWhat happened next? Why did he make that decision? How much time do we have? Where should we begin? Who told you that, and when did they say it? Can you explain it again, slowly, in simple words?\n\nPlease open the file, check the sound, and press the button when you are ready. Thank you for watching. If you enjoyed this video, share it with a friend who needs to hear this today. I will see you in the next one. Take care, and keep going.` },
];
const expressionLabels = ['excited-commentary', 'calm-narration', 'happy-friendly', 'serious-news', 'surprised', 'thoughtful', 'arguing-debate', 'storytelling'];
let voices = [];
let selectedId;
let generating = false;
let outputUrl;
let waveformPeaks = [];
let adapters = [];
let adaptersLoaded = false;
const seenCompletedJobs = new Set();
let activeDataset;
let trainingRefreshTimer;
let comparisonUrls = [];
let activeComparison;
let activeMicrophoneRecorder;
let trainingRecordingSnapshot = [];
let trainingJobSnapshot = [];

function renderWorkflowOverview() {
  const recordings = trainingRecordingSnapshot;
  const jobs = trainingJobSnapshot;
  const activeJob = jobs.find((job) => ['queued', 'running'].includes(job.status));
  const activePreparation = jobs.some((job) => job.kind !== 'training' && ['queued', 'running'].includes(job.status));
  const failedJob = jobs.find((job) => job.status === 'failed');
  const reviewRecording = recordings.find((item) => item.dataset_id && item.status === 'needs_review');
  const approvedRecording = recordings.find((item) => item.dataset_id && item.status === 'approved');
  const trainedAdapter = adapters[0];
  const stepStates = {
    reference: voices.length > 0 ? 'complete' : 'current',
    recordings: activePreparation ? 'working' : recordings.length ? 'complete' : 'current',
    review: approvedRecording ? 'complete' : reviewRecording ? 'current' : activePreparation ? 'working' : 'waiting',
    train: trainedAdapter ? 'complete' : (activeJob?.kind === 'training' ? 'working' : approvedRecording ? 'current' : 'waiting'),
  };
  const labels = { complete: 'Done', current: 'Your next step', waiting: 'Up next', working: 'In progress' };
  Object.entries(stepStates).forEach(([key, state]) => {
    const card = byId(`workflow-step-${key}`);
    card.dataset.state = state;
    byId(`workflow-status-${key}`).textContent = labels[state];
  });
  const completeCount = Object.values(stepStates).filter((state) => state === 'complete').length;
  byId('workflow-count').textContent = `${completeCount} of 4 steps`;
  byId('workflow-progress').value = completeCount;

  let next = { action: 'reference', href: '#voice-form', title: 'Save a short voice sample', description: 'Add a clear 5–10 second clip. It gives quick speech previews a voice reference.' };
  if (voices.length && !recordings.length) {
    next = { action: 'recordings', href: '#recording-guide', title: 'Prepare your training recordings', description: 'Use the guide to record clean speech. Training needs at least 30 minutes after transcript review.' };
  } else if (activeJob) {
    next = { action: 'monitor', href: '#training-recordings', title: activeJob.kind === 'training' ? 'Your voice training is running' : 'Your transcripts are being prepared', description: 'Check the job status and latest progress below. You can leave this page and return later.' };
  } else if (reviewRecording) {
    next = { action: 'review', href: '#dataset-review', title: 'Review your transcripts', description: 'Listen to each clip, correct any words, and approve the transcript before training.' };
  } else if (approvedRecording && !trainedAdapter) {
    next = { action: 'train', href: '#training-start-form', title: 'Your dataset is approved', description: 'Choose a voice name and training settings. A GPU job starts only when you press Start training.' };
  } else if (trainedAdapter) {
    next = { action: 'preview', href: '#speech-form', title: 'Preview your personalized voice', description: `Select “${trainedAdapter.id}” in the voice model menu, then generate and compare a sample.` };
  } else if (recordings.length) {
    next = { action: 'recordings', href: '#training-recordings', title: 'Check recording preparation', description: 'Your recordings are saved. Follow the preparation status below and review transcripts when they are ready.' };
  }
  byId('workflow-summary').textContent = trainedAdapter ? 'Your personalized voice is ready to preview.' : activeJob ? 'Your workflow is moving forward.' : `${completeCount} of 4 setup steps complete`;
  byId('workflow-next-title').textContent = next.title;
  byId('workflow-next-description').textContent = next.description;
  const continueLink = byId('workflow-continue');
  continueLink.href = next.href;
  continueLink.dataset.workflowAction = next.action;
  continueLink.textContent = next.action === 'monitor' ? 'View progress' : next.action === 'preview' ? 'Make a preview' : 'Continue';
  const notice = byId('workflow-notice');
  notice.hidden = !failedJob;
  notice.textContent = failedJob ? `A ${failedJob.kind === 'training' ? 'training' : 'transcription'} job failed: ${failedJob.error || 'Open the job details below for logs and recovery steps.'}` : '';
}

document.addEventListener('click', async (event) => {
  const link = event.target.closest('[data-workflow-action]');
  if (!link) return;
  const action = link.dataset.workflowAction;
  if (!['review', 'train', 'monitor', 'preview'].includes(action)) return;
  event.preventDefault();
  if (action === 'review' || action === 'train') {
    const candidate = action === 'review'
      ? trainingRecordingSnapshot.find((item) => item.dataset_id && item.status === 'needs_review')
      : trainingRecordingSnapshot.find((item) => item.dataset_id && item.status === 'approved');
    if (candidate) await openDataset(candidate.dataset_id);
  }
  if (action === 'preview' && adapters[0]) adapterChoice.value = adapters[0].id;
  const destination = action === 'monitor' ? byId('training-recordings') : action === 'train' ? trainingStartForm : action === 'preview' ? speechForm : datasetReview;
  destination?.scrollIntoView({ behavior: 'smooth', block: 'start' });
});

function report(target, message = '', isError = false) {
  target.hidden = !message;
  target.textContent = message;
  target.classList.toggle('error', isError);
}

function renderRecordingGuide() {
  const picker = byId('guide-sessions');
  const text = byId('guide-script-text');
  const title = byId('guide-script-title');
  const done = byId('sitting-done');
  const progress = byId('sitting-progress');
  const bar = byId('sitting-progress-bar');
  const expressions = byId('expression-checklist');
  let active = 0;
  const readState = (key) => { try { return localStorage.getItem(key) === 'true'; } catch { return false; } };
  const writeState = (key, value) => { try { localStorage.setItem(key, String(value)); } catch { /* Guide remains usable if storage is disabled. */ } };
  const renderProgress = () => {
    const completed = recordingSittings.filter((_, index) => readState(`recording-sitting-${index}`)).length;
    progress.textContent = `${completed} of ${recordingSittings.length} sittings complete`;
    bar.value = completed;
  };
  const selectSitting = (index) => {
    active = index;
    const sitting = recordingSittings[index];
    title.textContent = `Sitting ${index + 1} · ${sitting.title}`;
    text.textContent = sitting.text;
    text.lang = sitting.language;
    done.checked = readState(`recording-sitting-${index}`);
    [...picker.children].forEach((button, buttonIndex) => {
      button.setAttribute('aria-pressed', String(buttonIndex === index));
      button.classList.toggle('complete', readState(`recording-sitting-${buttonIndex}`));
    });
  };
  recordingSittings.forEach((sitting, index) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'guide-session';
    button.textContent = `${index + 1}. ${sitting.title}`;
    button.addEventListener('click', () => selectSitting(index));
    picker.append(button);
  });
  done.addEventListener('change', () => {
    writeState(`recording-sitting-${active}`, done.checked);
    renderProgress();
    selectSitting(active);
  });
  byId('copy-sitting').addEventListener('click', async (event) => {
    try {
      await navigator.clipboard.writeText(recordingSittings[active].text);
      event.currentTarget.textContent = 'Copied';
      setTimeout(() => { event.currentTarget.textContent = 'Copy this sitting'; }, 1600);
    } catch {
      report(trainingMessage, 'Clipboard access is unavailable here. Select the displayed text and copy it manually.', true);
    }
  });
  expressionLabels.forEach((label) => {
    const row = document.createElement('label');
    row.className = 'expression-item';
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = readState(`recording-expression-${label}`);
    checkbox.addEventListener('change', () => writeState(`recording-expression-${label}`, checkbox.checked));
    const name = document.createElement('span');
    name.textContent = label;
    row.append(checkbox, name);
    expressions.append(row);
  });
  renderProgress();
  selectSitting(0);
}

async function request(url, options = {}) {
  const response = await fetch(url, {
    ...options,
    headers: { 'X-Studio-Request': '1' },
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    const detail = typeof error.detail === 'string' ? error.detail : '';
    throw new Error(detail || `Request failed (${response.status}). Check your input and try again.`);
  }
  return response;
}

function updateGenerate() {
  generate.disabled = !selectedId || generating || !script.value.trim();
  byId('compare-voices').disabled = !selectedId || !adapterChoice.value || generating || !script.value.trim();
  generate.classList.toggle('busy', generating);
  byId('generate-label').textContent = generating ? 'Generating speech…' : 'Generate speech';
}

function statusPill(status) {
  const pill = document.createElement('span');
  pill.className = `status-pill ${status || ''}`;
  pill.textContent = String(status || 'unknown').replaceAll('_', ' ');
  return pill;
}

async function loadAdapters() {
  try {
    adapters = await (await request('/api/adapters')).json();
    adaptersLoaded = true;
    const selected = adapterChoice.value;
    adapterChoice.replaceChildren(new Option('Base V3 · reference conditioned', ''));
    adapters.forEach((adapter) => {
      const languages = (adapter.languages || []).join(' + ').toUpperCase();
      const score = Number.isFinite(Number(adapter.final_golden_loss))
        ? ` · held-out loss ${Number(adapter.final_golden_loss).toFixed(3)}` : '';
      adapterChoice.add(new Option(`${adapter.id} · ${languages || 'trained voice'}${score}`, adapter.id));
    });
    if (adapters.some((adapter) => adapter.id === selected)) adapterChoice.value = selected;
  } catch (error) {
    report(speechMessage, error.message, true);
  }
  updateGenerate();
  renderWorkflowOverview();
}

function renderVoices() {
  const list = byId('voices');
  const focusedVoice = list.contains(document.activeElement) ? document.activeElement.dataset.id : null;
  const selected = voices.find((voice) => voice.id === selectedId);
  const query = voiceSearch.value.trim().toLocaleLowerCase();
  const matchingVoices = voices.filter(({ name, filename }) => `${name} ${filename}`.toLocaleLowerCase().includes(query));
  voiceSearch.hidden = voices.length === 0;
  if (voiceSearch.hidden) voiceSearch.value = '';
  byId('voice-count').value = voices.length;
  byId('selected-label').textContent = selected?.name || 'No voice selected';
  byId('selected-voice').hidden = !selected;
  if (selected) {
    const source = `/api/voices/${selected.id}/audio`;
    if (reference.getAttribute('src') !== source) reference.src = source;
  } else if (reference.hasAttribute('src')) {
    reference.removeAttribute('src');
    reference.load();
  }

  if (!matchingVoices.length) {
    const empty = document.createElement('p');
    empty.className = 'empty';
    empty.textContent = voices.length ? 'No voices match your search.' : 'Add a short recording to save your first voice.';
    list.replaceChildren(empty);
  } else {
    const buttons = matchingVoices.map((voice) => {
      const button = document.createElement('button');
      const label = document.createElement('span');
      const filename = document.createElement('small');
      const icon = document.createElement('span');
      button.type = 'button';
      button.className = 'voice';
      button.dataset.id = voice.id;
      button.setAttribute('aria-pressed', String(voice.id === selectedId));
      icon.className = 'voice-icon';
      icon.textContent = '♪';
      icon.setAttribute('aria-hidden', 'true');
      filename.textContent = voice.filename;
      label.append(voice.name, filename);
      button.append(icon, label);
      button.addEventListener('click', () => {
        selectedId = voice.id;
        renderVoices();
      });
      return button;
    });
    list.replaceChildren(...buttons);
    buttons.find((button) => button.dataset.id === focusedVoice)?.focus();
  }
  updateGenerate();
}

async function loadVoices() {
  try {
    voices = await (await request('/api/voices')).json();
    selectedId = voices[0]?.id;
  } catch (error) {
    report(voiceMessage, error.message, true);
  }
  renderVoices();
  renderWorkflowOverview();
}

function addRecordingRow() {
  const row = document.createElement('div');
  row.className = 'recording-row';
  const languageLabel = document.createElement('label');
  languageLabel.textContent = 'Language';
  const languageSelect = document.createElement('select');
  languageSelect.name = 'language_id';
  languageSelect.setAttribute('aria-label', 'Recording language');
  languageSelect.add(new Option('English', 'en'));
  languageSelect.add(new Option('Hindi हिन्दी', 'hi'));
  languageLabel.append(languageSelect);
  const fileLabel = document.createElement('label');
  fileLabel.textContent = 'Long recording';
  const input = document.createElement('input');
  input.type = 'file';
  input.name = 'recording';
  input.accept = '.wav,.mp3,.flac,.m4a,.ogg,.webm';
  input.required = true;
  fileLabel.append(input);
  const capture = document.createElement('div');
  capture.className = 'recording-capture';
  const record = document.createElement('button');
  record.type = 'button';
  record.className = 'outline record-button';
  record.textContent = '● Record with microphone';
  const clock = document.createElement('span');
  clock.className = 'recording-clock';
  clock.textContent = '00:00';
  const note = document.createElement('small');
  note.className = 'recording-note';
  note.textContent = 'Or choose a file above. Your browser asks for microphone permission only after you press Record.';
  const preview = document.createElement('audio');
  preview.className = 'recording-preview';
  preview.controls = true;
  preview.preload = 'none';
  preview.hidden = true;
  capture.append(record, clock, note);
  row.append(languageLabel, fileLabel, capture);
  let recorder;
  let stream;
  let chunks = [];
  let timer;
  let startedAt = 0;
  let previewUrl;
  let overflow = false;
  const stopClock = () => { if (timer) window.clearInterval(timer); timer = undefined; };
  const updateClock = () => {
    const seconds = Math.floor((Date.now() - startedAt) / 1000);
    clock.textContent = `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
  };
  const setPreview = (blob) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(blob);
    preview.src = previewUrl;
    preview.hidden = false;
  };
  input.addEventListener('change', () => {
    const chosen = input.files[0];
    if (chosen) {
      note.textContent = `${chosen.name} · ${(chosen.size / 1024 / 1024).toFixed(1)} MB`;
      setPreview(chosen);
    }
  });
  record.addEventListener('click', async () => {
    if (recorder?.state === 'recording') {
      recorder.stop();
      record.disabled = true;
      record.textContent = 'Finishing recording…';
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      note.textContent = 'Microphone recording is unavailable in this browser. Choose an audio file above instead.';
      return;
    }
    if (activeMicrophoneRecorder && activeMicrophoneRecorder.state === 'recording') {
      note.textContent = 'Stop the other microphone recording before starting another.';
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/webm']
        .find((type) => MediaRecorder.isTypeSupported(type));
      recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      activeMicrophoneRecorder = recorder;
      chunks = [];
      overflow = false;
      startedAt = Date.now();
      updateClock();
      timer = window.setInterval(updateClock, 1000);
      record.classList.add('is-recording');
      record.textContent = '■ Stop recording';
      note.textContent = 'Recording… Speak naturally, then press Stop when you are done.';
      recorder.addEventListener('dataavailable', (event) => {
        if (!event.data.size) return;
        const bytes = chunks.reduce((sum, chunk) => sum + chunk.size, 0) + event.data.size;
        if (bytes > 256 * 1024 * 1024) {
          overflow = true;
          recorder.stop();
          return;
        }
        chunks.push(event.data);
      });
      recorder.addEventListener('stop', () => {
        stream?.getTracks().forEach((track) => track.stop());
        stopClock();
        activeMicrophoneRecorder = undefined;
        record.disabled = false;
        record.classList.remove('is-recording');
        record.textContent = '↻ Record again';
        if (overflow || !chunks.length) {
          note.textContent = overflow ? 'Recording exceeded the 256 MiB upload limit. Use a shorter session or a compressed file.' : 'No audio was captured. Try again or choose an audio file.';
          chunks = [];
          return;
        }
        const blob = new Blob(chunks, { type: recorder.mimeType || 'audio/webm' });
        const extension = blob.type.includes('ogg') ? 'ogg' : 'webm';
        const recordedFile = new File([blob], `studio-recording-${Date.now()}.${extension}`, { type: blob.type });
        try {
          const transfer = new DataTransfer();
          transfer.items.add(recordedFile);
          input.files = transfer.files;
          input.dispatchEvent(new Event('change', { bubbles: true }));
          note.textContent = `Recording ready · ${(blob.size / 1024 / 1024).toFixed(1)} MB. Play it back before uploading.`;
        } catch {
          note.textContent = 'Recording finished, but this browser cannot attach it to the upload. Please choose an audio file instead.';
        }
        chunks = [];
      }, { once: true });
      recorder.start(1000);
    } catch (error) {
      stream?.getTracks().forEach((track) => track.stop());
      stopClock();
      activeMicrophoneRecorder = undefined;
      record.classList.remove('is-recording');
      record.textContent = '● Record with microphone';
      note.textContent = error.name === 'NotAllowedError'
        ? 'Microphone access was blocked. Allow microphone access for this site, or choose an audio file above.'
        : `Could not start microphone recording: ${error.message || 'check your microphone and try again.'}`;
    }
  });
  const remove = document.createElement('button');
  remove.type = 'button';
  remove.className = 'quiet';
  remove.textContent = 'Remove';
  remove.addEventListener('click', () => {
    if (recorder?.state === 'recording') recorder.stop();
    stopClock();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if (recordingRows.children.length > 1) row.remove();
    else {
      input.value = '';
      preview.hidden = true;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = undefined;
      note.textContent = 'Choose an audio file or record a new session.';
      record.textContent = '● Record with microphone';
      clock.textContent = '00:00';
    }
  });
  capture.append(preview);
  row.append(remove);
  recordingRows.append(row);
}

function renderTrainingItems(recordings, jobs) {
  const items = [];
  recordings.forEach((recording) => {
    const card = document.createElement('article');
    card.className = 'training-item';
    const header = document.createElement('div');
    header.className = 'training-item-header';
    const name = document.createElement('strong');
    name.textContent = recording.filename || recording.id;
    header.append(name, statusPill(recording.status));
    const meta = document.createElement('small');
    meta.textContent = `${(recording.language_id || '').toUpperCase()} · uploaded ${new Date(recording.created_at * 1000).toLocaleString()}`;
    card.append(header, meta);
    const actions = document.createElement('div');
    actions.className = 'training-item-actions';
    if (recording.dataset_id && ['needs_review', 'approved'].includes(recording.status)) {
      const review = document.createElement('button');
      review.className = 'text-button';
      review.type = 'button';
      review.textContent = 'Review transcript';
      review.addEventListener('click', () => openDataset(recording.dataset_id));
      actions.append(review);
    }
    const remove = document.createElement('button');
    remove.className = 'text-button';
    remove.type = 'button';
    remove.textContent = 'Delete recording';
    remove.addEventListener('click', async () => {
      if (!window.confirm(`Delete “${recording.filename || recording.id}”? Linked clips will also be removed. Approved or active datasets are protected.`)) return;
      try {
        await request(`/api/training/recordings/${recording.id}`, { method: 'DELETE' });
        report(trainingMessage, 'Recording and its unprotected dataset clips were deleted.');
        await refreshTraining();
      } catch (error) {
        report(trainingMessage, error.message, true);
      }
    });
    actions.append(remove);
    card.append(actions);
    items.push(card);
  });
  jobs.forEach((job) => {
    const card = document.createElement('article');
    card.className = 'training-item';
    const header = document.createElement('div');
    header.className = 'training-item-header';
    const title = document.createElement('strong');
    title.textContent = job.kind === 'training' ? `Training · ${job.voice_id || ''}` : 'Transcript preparation';
    header.append(title, statusPill(job.status));
    card.append(header);
    if (job.status === 'running' || job.status === 'queued') {
      const progress = document.createElement('progress');
      progress.max = 1;
      progress.value = Number(job.progress || 0);
      card.append(progress);
    }
    const detail = document.createElement('small');
    detail.textContent = job.error || job.logs?.at(-1)?.message || `Job ${job.id}`;
    if (job.error) detail.classList.add('error');
    card.append(detail);
    if (job.metrics?.length) {
      const metric = document.createElement('small');
      const latest = job.metrics.at(-1);
      const display = (value) => Number.isFinite(Number(value)) ? Number(value).toFixed(3) : '—';
      metric.textContent = `Epoch ${latest.epoch}: train ${display(latest.train_loss)} · validation ${display(latest.validation_loss)} · golden ${display(latest.golden_loss)} · golden token accuracy ${display(latest.golden_speech_token_accuracy)}`;
      card.append(metric);
    }
    if (job.baseline) {
      const baseline = document.createElement('small');
      baseline.textContent = `Base V3 held-out baseline: validation loss ${Number(job.baseline.validation_loss).toFixed(3)} · golden loss ${Number(job.baseline.golden_loss).toFixed(3)}`;
      card.append(baseline);
    }
    if (job.overfit_check) {
      const overfit = document.createElement('small');
      overfit.textContent = `Single-batch sanity check ${job.overfit_check.passed ? 'passed' : 'failed'}: ${Number(job.overfit_check.initial_loss).toFixed(3)} → ${Number(job.overfit_check.final_loss).toFixed(3)}`;
      card.append(overfit);
    }
    if (job.logs?.length > 1) {
      const details = document.createElement('details');
      const summary = document.createElement('summary');
      summary.textContent = `Show ${job.logs.length} job log messages`;
      const logList = document.createElement('ul');
      job.logs.slice(-20).forEach((entry) => {
        const line = document.createElement('li');
        line.textContent = `${new Date(entry.time * 1000).toLocaleTimeString()} · ${entry.message}`;
        logList.append(line);
      });
      details.append(summary, logList);
      card.append(details);
    }
    if (job.dataset_id && ['needs_review', 'approved'].includes(job.status)) {
      const review = document.createElement('button');
      review.className = 'text-button';
      review.type = 'button';
      review.textContent = 'Open transcript review';
      review.addEventListener('click', () => openDataset(job.dataset_id));
      card.append(review);
    }
    items.push(card);
  });
  if (!items.length) {
    const empty = document.createElement('p');
    empty.className = 'empty';
    empty.textContent = 'No training recordings or jobs yet.';
    items.push(empty);
  }
  trainingRecords.replaceChildren(...items);
}

async function refreshTraining() {
  try {
    const [recordings, jobs] = await Promise.all([
      request('/api/training/recordings').then((response) => response.json()),
      request('/api/training/jobs').then((response) => response.json()),
    ]);
    trainingRecordingSnapshot = recordings;
    trainingJobSnapshot = jobs;
    renderTrainingItems(recordings, jobs);
    byId('studio-connection-help').hidden = true;
    renderWorkflowOverview();
    const active = jobs.some((job) => ['queued', 'running'].includes(job.status));
    if (active && !trainingRefreshTimer) {
      trainingRefreshTimer = window.setInterval(() => refreshTraining().catch(() => {}), 4000);
    } else if (!active && trainingRefreshTimer) {
      window.clearInterval(trainingRefreshTimer);
      trainingRefreshTimer = undefined;
    }
    const newlyCompleted = jobs.some((job) => {
      if (job.status !== 'completed' || seenCompletedJobs.has(job.id)) return false;
      seenCompletedJobs.add(job.id);
      return true;
    });
    if (!adaptersLoaded || newlyCompleted) loadAdapters();
  } catch (error) {
    report(trainingMessage, error.message, true);
    byId('studio-connection-help').hidden = false;
    renderWorkflowOverview();
  }
}

async function openDataset(datasetId) {
  try {
    const dataset = await (await request(`/api/training/datasets/${datasetId}`)).json();
    activeDataset = dataset;
    const cards = dataset.clips_data.map((clip) => {
      const card = document.createElement('article');
      card.className = 'clip-review';
      const meta = document.createElement('div');
      meta.className = 'clip-meta';
      meta.textContent = `${clip.clip_id} · ${clip.duration_seconds}s · ${clip.language_id.toUpperCase()}`;
      const audio = document.createElement('audio');
      audio.controls = true;
      audio.preload = 'none';
      audio.src = clip.audio_url;
      const transcriptLabel = document.createElement('label');
      transcriptLabel.textContent = 'Transcript';
      const transcript = document.createElement('textarea');
      transcript.dataset.clipId = clip.clip_id;
      transcript.value = clip.transcription;
      transcriptLabel.append(transcript);
      const review = document.createElement('div');
      review.className = 'review-actions';
      const statusLabel = document.createElement('label');
      statusLabel.textContent = 'Review status';
      const status = document.createElement('select');
      status.dataset.clipId = clip.clip_id;
      status.add(new Option('Needs review', 'needs_review'));
      status.add(new Option('Approved', 'approved'));
      status.value = clip.review_status;
      statusLabel.append(status);
      review.append(statusLabel, statusPill(clip.review_status));
      card.append(meta, audio, transcriptLabel, review);
      return card;
    });
    if (!cards.length) {
      const empty = document.createElement('p');
      empty.className = 'empty';
      empty.textContent = 'This dataset has no remaining clips.';
      cards.push(empty);
    }
    const actions = document.createElement('div');
    actions.className = 'review-actions';
    const approveAll = document.createElement('button');
    approveAll.className = 'outline';
    approveAll.type = 'button';
    approveAll.textContent = 'Approve all reviewed clips';
    approveAll.addEventListener('click', () => datasetReview.querySelectorAll('select[data-clip-id]').forEach((select) => { select.value = 'approved'; }));
    const save = document.createElement('button');
    save.className = 'primary';
    save.type = 'button';
    save.textContent = 'Save transcript review';
    save.addEventListener('click', async () => {
      save.disabled = true;
      const changes = [...datasetReview.querySelectorAll('textarea[data-clip-id]')].map((input) => ({
        clip_id: input.dataset.clipId,
        transcription: input.value,
        review_status: datasetReview.querySelector(`select[data-clip-id="${input.dataset.clipId}"]`).value,
      }));
      try {
        const result = await (await request(`/api/training/datasets/${datasetId}`, {
          method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ clips: changes }),
        })).json();
        report(trainingMessage, result.status === 'approved' ? `Dataset approved · ${result.total_minutes} minutes. You can start training below.` : 'Transcript changes saved. Approve every clip and reach 30 minutes to unlock training.');
        await openDataset(datasetId);
        await refreshTraining();
      } catch (error) {
        report(trainingMessage, error.message, true);
      } finally {
        save.disabled = false;
      }
    });
    if (dataset.status !== 'approved') actions.append(approveAll, save);
    else if (!dataset.training_started) {
      const reopen = document.createElement('button');
      reopen.className = 'outline';
      reopen.type = 'button';
      reopen.textContent = 'Reopen transcript review';
      reopen.addEventListener('click', async () => {
        if (!window.confirm('Reopen this dataset? Every clip will need approval again.')) return;
        try {
          await request(`/api/training/datasets/${datasetId}`, {
            method: 'PATCH', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ reopen: true }),
          });
          await openDataset(datasetId);
          await refreshTraining();
        } catch (error) {
          report(trainingMessage, error.message, true);
        }
      });
      actions.append(reopen);
    }
    const summary = document.createElement('p');
    summary.className = 'training-intro';
    summary.textContent = `${dataset.clips} clips · ${dataset.total_minutes} minutes · ${dataset.status.replaceAll('_', ' ')}`;
    datasetReview.replaceChildren(summary, ...cards, actions);
    trainingStartForm.hidden = dataset.status !== 'approved';
    byId('training-dataset-id').value = dataset.id;
  } catch (error) {
    report(trainingMessage, error.message, true);
  }
}

byId('add-recording').addEventListener('click', addRecordingRow);
addRecordingRow();
renderRecordingGuide();

byId('training-upload-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const form = new FormData();
  const rows = [...recordingRows.querySelectorAll('.recording-row')];
  let totalBytes = 0;
  for (const row of rows) {
    const file = row.querySelector('input[type="file"]').files[0];
    if (!file) { report(trainingMessage, 'Choose a recording for each row.', true); return; }
    totalBytes += file.size;
    form.append('languages', row.querySelector('select').value);
    form.append('recordings', file);
  }
  if (totalBytes > 256 * 1024 * 1024) { report(trainingMessage, 'Combined recordings must be under 256 MiB.', true); return; }
  const submit = event.submitter;
  submit.disabled = true;
  report(trainingMessage, 'Uploading recordings and queueing transcription…');
  try {
    const job = await (await request('/api/training/preparations', { method: 'POST', body: form })).json();
    report(trainingMessage, `Transcription queued · job ${job.id}. Transcript approval is required before training.`);
    event.target.reset();
    recordingRows.replaceChildren();
    addRecordingRow();
    await refreshTraining();
  } catch (error) {
    report(trainingMessage, error.message, true);
  } finally {
    submit.disabled = false;
  }
});

trainingStartForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const form = new FormData(trainingStartForm);
  const submit = byId('start-training');
  submit.disabled = true;
  report(trainingMessage, 'Training submitted to Modal. GPU training starts only after this explicit action.');
  try {
    const job = await (await request('/api/training/jobs', { method: 'POST', body: form })).json();
    report(trainingMessage, `Training job ${job.id} is queued for ${job.voice_id}.`);
    await refreshTraining();
  } catch (error) {
    report(trainingMessage, error.message, true);
  } finally {
    submit.disabled = false;
  }
});

function showFile() {
  const file = fileInput.files[0];
  byId('filename').textContent = file?.name || 'Drop a recording or browse';
  byId('file-detail').textContent = file ? `${(file.size / 1024 / 1024).toFixed(2)} MB · Click to replace` : 'WAV, MP3, FLAC, M4A or OGG · up to 15 MB';
  dropZone.classList.toggle('has-file', Boolean(file));
  let error = '';
  if (file && !/\.(wav|mp3|flac|m4a|ogg)$/i.test(file.name)) error = 'Choose a WAV, MP3, FLAC, M4A, or OGG recording.';
  if (file && file.size > 15 * 1024 * 1024) error = 'Choose a clip up to 15 MB.';
  fileInput.setCustomValidity(error);
  if (file && !error && !voiceName.value.trim()) voiceName.value = file.name.replace(/\.[^.]+$/, '').slice(0, 80);
  report(voiceMessage, error, Boolean(error));
}

fileInput.addEventListener('change', showFile);
voiceSearch.addEventListener('input', renderVoices);

dropZone.addEventListener('dragover', (event) => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = 'copy';
  dropZone.classList.add('dragging');
});
dropZone.addEventListener('dragleave', (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove('dragging');
});
dropZone.addEventListener('drop', (event) => {
  event.preventDefault();
  dropZone.classList.remove('dragging');
  const files = event.dataTransfer.files;
  if (files.length !== 1) {
    report(voiceMessage, 'Drop one recording at a time.', true);
    return;
  }
  fileInput.files = files;
  showFile();
});

voiceForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  report(voiceMessage, 'Saving voice…');
  try {
    const voice = await (await request('/api/voices', { method: 'POST', body: new FormData(voiceForm) })).json();
    voices.unshift(voice);
    selectedId = voice.id;
    voiceForm.reset();
    voiceSearch.value = '';
    showFile();
    renderVoices();
    report(voiceMessage, 'Voice saved.');
  } catch (error) {
    report(voiceMessage, error.message, true);
  } finally {
    button.disabled = false;
  }
});

removeVoice.addEventListener('click', async () => {
  const voice = voices.find(({ id }) => id === selectedId);
  if (!voice || !window.confirm(`Remove “${voice.name}” and its reference recording?`)) return;
  removeVoice.disabled = true;
  try {
    await request(`/api/voices/${voice.id}`, { method: 'DELETE' });
    voices = voices.filter(({ id }) => id !== voice.id);
    if (selectedId === voice.id) selectedId = voices[0]?.id;
    renderVoices();
    report(voiceMessage, 'Voice removed.');
  } catch (error) {
    report(voiceMessage, error.message, true);
  } finally {
    removeVoice.disabled = false;
  }
});

function updateScript() {
  byId('characters').value = `${script.value.length} / 500`;
  byId('sample-script').disabled = Boolean(script.value.trim()) && !Object.values(samples).includes(script.value);
  updateGenerate();
}
script.addEventListener('input', updateScript);
byId('sample-script').addEventListener('click', () => {
  script.value = samples[language.value];
  updateScript();
  script.focus();
});
language.addEventListener('change', () => {
  if (Object.values(samples).includes(script.value)) {
    script.value = samples[language.value];
    updateScript();
  }
});
adapterChoice.addEventListener('change', updateGenerate);
byId('exaggeration').addEventListener('input', ({ target }) => {
  byId('expression-value').value = Number(target.value).toFixed(1);
});

function timeLabel(seconds) {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

function drawWaveform() {
  if (!waveformPeaks.length) return;
  const width = waveform.clientWidth;
  const height = waveform.clientHeight;
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  waveform.width = Math.round(width * scale);
  waveform.height = Math.round(height * scale);
  const canvas = waveform.getContext('2d');
  canvas.scale(scale, scale);
  const progress = resultPlayer.currentTime / resultPlayer.duration || 0;
  const step = width / waveformPeaks.length;
  waveformPeaks.forEach((peak, index) => {
    const bar = Math.max(2, peak * height * 0.84);
    canvas.fillStyle = index / waveformPeaks.length < progress ? '#6840c1' : '#c4b0ec';
    canvas.fillRect(index * step, (height - bar) / 2, Math.max(1, step * 0.58), bar);
  });
}

async function showWaveform(blob, url) {
  try {
    const context = new OfflineAudioContext(1, 1, 24000);
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    if (outputUrl !== url) return;
    const track = decoded.getChannelData(0);
    const bars = 80;
    waveformPeaks = Array.from({ length: bars }, (_, index) => {
      const from = Math.floor(index * track.length / bars);
      const to = Math.floor((index + 1) * track.length / bars);
      let peak = 0;
      for (let i = from; i < to; i++) peak = Math.max(peak, Math.abs(track[i]));
      return peak;
    });
    byId('timeline').hidden = false;
    updateTimeline();
  } catch {
    // Audio playback and downloads still work if waveform decoding is unavailable.
  }
}

function updateTimeline() {
  if (!Number.isFinite(resultPlayer.duration)) return;
  seek.max = resultPlayer.duration;
  seek.value = resultPlayer.currentTime;
  const elapsed = timeLabel(resultPlayer.currentTime);
  const duration = timeLabel(resultPlayer.duration);
  byId('elapsed').textContent = elapsed;
  byId('duration').textContent = duration;
  seek.setAttribute('aria-valuetext', `${elapsed} of ${duration}`);
  drawWaveform();
}

seek.addEventListener('input', () => { resultPlayer.currentTime = Number(seek.value); });
resultPlayer.addEventListener('loadedmetadata', updateTimeline);
resultPlayer.addEventListener('timeupdate', updateTimeline);
new ResizeObserver(drawWaveform).observe(waveform);
reference.addEventListener('play', () => resultPlayer.pause());
resultPlayer.addEventListener('play', () => reference.pause());

speechForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!selectedId || generating) return;
  const body = new FormData(speechForm);
  body.set('voice_id', selectedId);
  generating = true;
  updateGenerate();
  report(speechMessage, 'Generating speech… This can take a minute when the GPU starts up.');
  try {
    const audio = await (await request('/api/generate', { method: 'POST', body })).blob();
    if (outputUrl) URL.revokeObjectURL(outputUrl);
    outputUrl = URL.createObjectURL(audio);
    waveformPeaks = [];
    byId('timeline').hidden = true;
    resultPlayer.src = outputUrl;
    byId('download').href = outputUrl;
    byId('download').download = `chatter-box-${body.get('language_id')}.wav`;
    byId('output').hidden = false;
    byId('output-empty').hidden = true;
    report(speechMessage, 'Speech ready to play or download.');
    showWaveform(audio, outputUrl);
  } catch (error) {
    report(speechMessage, error.message, true);
  } finally {
    generating = false;
    updateGenerate();
  }
});

byId('compare-voices').addEventListener('click', async () => {
  if (!selectedId || !adapterChoice.value || generating) return;
  generating = true;
  updateGenerate();
  report(speechMessage, 'Generating both versions with the same script and reference…');
  try {
    const requestAudio = async (adapterId) => {
      const body = new FormData(speechForm);
      body.set('voice_id', selectedId);
      body.set('adapter_id', adapterId);
      return (await request('/api/generate', { method: 'POST', body })).blob();
    };
    const [baseBlob, trainedBlob] = await Promise.all([requestAudio(''), requestAudio(adapterChoice.value)]);
    comparisonUrls.forEach(URL.revokeObjectURL);
    const baseUrl = URL.createObjectURL(baseBlob);
    const trainedUrl = URL.createObjectURL(trainedBlob);
    comparisonUrls = [baseUrl, trainedUrl];
    const baseFirst = crypto.getRandomValues(new Uint8Array(1))[0] % 2 === 0;
    activeComparison = {
      id: crypto.randomUUID(),
      voiceA: baseFirst ? 'base' : 'trained',
      voiceB: baseFirst ? 'trained' : 'base',
      adapterId: adapterChoice.value,
      language: language.value,
      text: script.value.trim(),
      referenceVoiceId: selectedId,
      createdAt: new Date().toISOString(),
      revealed: false,
    };
    byId('base-preview').src = baseFirst ? baseUrl : trainedUrl;
    byId('trained-preview').src = baseFirst ? trainedUrl : baseUrl;
    byId('comparison-label').textContent = `${language.value.toUpperCase()} · model labels hidden until review is saved`;
    byId('blind-review-form').reset();
    byId('blind-review-form').querySelectorAll('fieldset, input, textarea, button[type="submit"]').forEach((input) => { input.disabled = false; });
    byId('blind-review-result').hidden = true;
    byId('comparison').hidden = false;
    report(speechMessage, 'Blind previews are ready. Submit your ratings to reveal their model labels.');
  } catch (error) {
    report(speechMessage, error.message, true);
  } finally {
    generating = false;
    updateGenerate();
  }
});

byId('base-preview').addEventListener('play', () => byId('trained-preview').pause());
byId('trained-preview').addEventListener('play', () => byId('base-preview').pause());

byId('blind-review-form').addEventListener('submit', (event) => {
  event.preventDefault();
  if (!activeComparison || activeComparison.revealed || !event.currentTarget.reportValidity()) return;
  const form = new FormData(event.currentTarget);
  const record = {
    ...activeComparison,
    ratings: {
      speaker_similarity: form.get('speaker'),
      clarity: form.get('clarity'),
      naturalness: form.get('naturalness'),
    },
    notes: byId('blind-review-notes').value.trim(),
    revealedAt: new Date().toISOString(),
  };
  let reviews = [];
  try {
    const storedReviews = JSON.parse(localStorage.getItem('chatterbox-blind-reviews') || '[]');
    if (Array.isArray(storedReviews)) reviews = storedReviews;
  } catch { /* Start a clean local review history if storage was edited. */ }
  reviews.push(record);
  try { localStorage.setItem('chatterbox-blind-reviews', JSON.stringify(reviews)); } catch {
    report(byId('blind-review-result'), 'Could not save review in this browser. Download is available only after local storage succeeds.', true);
    return;
  }
  activeComparison.revealed = true;
  const labelFor = (model) => model === 'base' ? 'Base V3' : `Trained adapter ${record.adapterId}`;
  byId('blind-review-result').hidden = false;
  byId('blind-review-result').classList.remove('error');
  byId('blind-review-result').textContent = `Review saved. Voice A: ${labelFor(record.voiceA)} · Voice B: ${labelFor(record.voiceB)}. Review history is stored only in this browser.`;
  event.currentTarget.querySelectorAll('fieldset, textarea, button[type="submit"]').forEach((input) => { input.disabled = true; });
});

byId('download-reviews').addEventListener('click', () => {
  let reviews = [];
  try {
    const storedReviews = JSON.parse(localStorage.getItem('chatterbox-blind-reviews') || '[]');
    if (Array.isArray(storedReviews)) reviews = storedReviews;
  } catch { /* Ignore malformed local data. */ }
  if (!reviews.length) { report(byId('blind-review-result'), 'No saved blind reviews are available yet.', true); return; }
  const downloadUrl = URL.createObjectURL(new Blob([JSON.stringify(reviews, null, 2)], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = downloadUrl;
  link.download = 'chatterbox-blind-reviews.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
});

byId('clear-review-history').addEventListener('click', () => {
  let hasReviews = false;
  try {
    const storedReviews = JSON.parse(localStorage.getItem('chatterbox-blind-reviews') || '[]');
    hasReviews = Array.isArray(storedReviews) && storedReviews.length > 0;
  } catch { /* Clear malformed local review data too. */ }
  if (!hasReviews) { report(byId('blind-review-result'), 'There is no saved review history to clear.'); return; }
  if (!window.confirm('Clear all blind review ratings stored in this browser? Download the JSON file first if you need a copy.')) return;
  localStorage.removeItem('chatterbox-blind-reviews');
  report(byId('blind-review-result'), 'Saved blind review history cleared from this browser.');
});

function clearGeneratedOutput() {
  resultPlayer.pause();
  resultPlayer.removeAttribute('src');
  resultPlayer.load();
  if (outputUrl) URL.revokeObjectURL(outputUrl);
  outputUrl = undefined;
  waveformPeaks = [];
  byId('timeline').hidden = true;
  byId('download').removeAttribute('href');
  byId('output').hidden = true;
  byId('output-empty').hidden = false;
  report(speechMessage, 'Generated audio deleted.');
}

function clearComparison() {
  const basePreview = byId('base-preview');
  const trainedPreview = byId('trained-preview');
  basePreview.pause();
  trainedPreview.pause();
  basePreview.removeAttribute('src');
  trainedPreview.removeAttribute('src');
  basePreview.load();
  trainedPreview.load();
  comparisonUrls.forEach(URL.revokeObjectURL);
  comparisonUrls = [];
  activeComparison = undefined;
  byId('blind-review-form').reset();
  byId('blind-review-result').hidden = true;
  byId('comparison').hidden = true;
  byId('comparison-label').textContent = 'Same script · same reference';
  report(speechMessage, 'Voice comparison deleted.');
}

byId('clear-output').addEventListener('click', clearGeneratedOutput);
byId('clear-comparison').addEventListener('click', clearComparison);

loadVoices();
loadAdapters();
refreshTraining();
