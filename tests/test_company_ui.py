"""Company workspaces in the UIs. Proof Desk's own scripts run in Node on a small fake page and get
answers that the real API gave; Streamlit runs against the real API. Only the LLM and embeddings are fakes."""
from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import requests

from campaignforge.company.uploads import MAX_LOGO_BYTES, MAX_PDF_BYTES, MAX_WORDS_BYTES
from campaignforge.store import DOC_TYPES
from campaignforge.store.database import STATUSES
from tests.company_fakes import ALDER, BIRCH, pdf, zentrova_defaults
from tests.test_api_companies import add, client, home, ingest, until  # noqa: F401 - client, home: fixtures
from tests.test_docker_files import COMPOSE, IGNORE, instructions
from tests.test_pillar7_requirements import to_requests
from tests.test_web_ui import NODE, WEB, needs_node, run_js

ROOT = Path(__file__).resolve().parents[1]
README = " ".join((ROOT / "README.md").read_text("utf-8").split())
ZENTROVA = "Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube"

# A page with real parents, attributes and events, enough for app.js and every view. Timers run 20x faster.
# `answers`: "METHOD /path" -> the answers to give in turn; the last one is repeated. An answer may be
# {status, body, wait}; anything without `body` is itself the answer, with a 200.
PAGE = """
import { readFileSync } from 'node:fs';
const data = JSON.parse(readFileSync(new URL('./data.json', import.meta.url), 'utf8'));
const fits = (el, one) => { const last = one.trim().split(/\\s+(?![^\\[]*\\])/).at(-1);
  const tag = last.match(/^[a-z]\\w*/i)?.[0]; if (tag && el.tagName !== tag.toUpperCase()) return false;
  if ((last.match(/\\.[\\w-]+/g) ?? []).some((c) => !el.className.split(' ').includes(c.slice(1)))) return false;
  return [...last.matchAll(/\\[([\\w-]+)(?:="?([^\\]"]*)"?)?\\]/g)].every(([, k, v]) => k in el.attrs && (v === undefined || el.attrs[k] === v)); };
class El {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.kids = []; this.attrs = {}; this.on = {}; this.className = ''; this.validity = {};
    this.style = {}; this.parentElement = null; this.disabled = false; this.files = []; this.value = '';
    this.classList = { toggle: (c, on) => { const s = new Set(this.className.split(' ')); if (on) s.add(c); else s.delete(c); this.className = [...s].join(' '); } };
    this.dataset = new Proxy({}, { get: (_, k) => this.attrs[`data-${k}`] }); }
  get id() { return this.attrs.id ?? ''; }
  get hidden() { return 'hidden' in this.attrs; }
  set hidden(on) { if (on) this.attrs.hidden = ''; else delete this.attrs.hidden; }
  get children() { return this.kids.filter((k) => k instanceof El); }
  get isConnected() { return this === body || Boolean(this.parentElement?.isConnected); }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === 'disabled') this.disabled = true; }
  getAttribute(k) { return this.attrs[k] ?? null; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(k, f) { (this.on[k] ??= []).push(f); }
  append(...kids) { for (const k of kids) { if (k instanceof El) k.parentElement = this; this.kids.push(k); } }
  prepend(...kids) { const old = this.kids; this.kids = []; this.append(...kids, ...old); }
  replaceChildren(...kids) { this.children.forEach((k) => { k.parentElement = null; }); this.kids = []; this.append(...kids); }
  remove() { if (this.parentElement) this.parentElement.kids = this.parentElement.kids.filter((k) => k !== this); this.parentElement = null; }
  focus() { if (!this.disabled) document.activeElement = this; }
  contains(el) { for (let e = el; e; e = e.parentElement) if (e === this) return true; return false; }
  closest(sel) { for (let e = this; e; e = e.parentElement) if (fits(e, sel)) return e; return null; }
  querySelectorAll(sel) { return this.children.flatMap((k) => [...(sel.split(',').some((s) => fits(k, s)) ? [k] : []), ...k.querySelectorAll(sel)]); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null; }
  getBoundingClientRect() { return { top: 0 }; }
  scrollTo() {}
  get textContent() { return this.kids.map((k) => (k instanceof El ? k.textContent : String(k))).join(''); }
  set textContent(text) { this.kids = [String(text)]; }
  async fire(kind) { for (const f of this.on[kind] ?? []) await f({ target: this, preventDefault() {} }); }
}
const make = (tag, attrs = {}, ...kids) => { const e = new El(tag); Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v)); e.append(...kids); return e; };
const body = new El('body');
body.append(make('a', { 'data-skip': '' }), make('a', { 'data-nav': 'home' }), make('a', { 'data-nav': 'new' }), make('a', { 'data-nav': 'companies' }),
  make('div', { hidden: '' }, make('select', { id: 'company' })), make('main', { id: 'main' }), make('p', { id: 'announcer' }));
const later = globalThis.setTimeout, listeners = {}, sent = [], answers = data.answers, address = { hash: data.hash ?? '#/' };
globalThis.document = { createElement: (t) => new El(t), activeElement: body, title: '',
  getElementById: (id) => body.querySelectorAll(`[id="${id}"]`)[0] ?? null, querySelectorAll: (s) => body.querySelectorAll(s), querySelector: (s) => body.querySelector(s) };
globalThis.ResizeObserver = class { observe() {} disconnect() {} unobserve() {} };
globalThis.FormData = class { constructor() { this.fields = {}; } append(k, v) { this.fields[k] = v?.name ?? v; } };
Object.assign(globalThis, { matchMedia: () => ({ matches: true, addEventListener() {} }), scrollTo() {}, setInterval() {}, addEventListener: (k, f) => { listeners[k] = f; },
  setTimeout: (f, ms) => later(f, ms / 20),
  location: { get hash() { return address.hash; }, set hash(h) { address.hash = h; listeners.hashchange?.(); } },
  fetch: async (path, options = {}) => {
    const key = `${options.method ?? 'GET'} ${path}`;
    sent.push(options.body ? [key, options.body.fields ?? JSON.parse(options.body)] : [key]);
    const list = answers[key];
    if (!list) return { ok: false, status: 404, json: async () => ({ detail: `no answer for ${key}` }) };
    const a = list.length > 1 ? list.shift() : list[0], { status, body: said, wait = 0 } = 'body' in a ? { status: 200, ...a } : { status: 200, body: a };
    if (wait) await new Promise((r) => later(r, wait));
    return { ok: status < 400, status, json: async () => structuredClone(said) }; } });
const settle = (ms = 30) => new Promise((r) => later(r, ms));
const main = document.getElementById('main'), picker = document.getElementById('company'), byId = (id) => document.getElementById(id);
const button = (text) => main.querySelectorAll('button').find((b) => b.textContent === text);
const shown = () => main.textContent;
const go = async (hash) => { location.hash = hash; await settle(); };
const pick = async (id) => { picker.value = id; await picker.fire('change'); await settle(); };
const type = async (id, text) => { byId(id).value = text; await byId(id).fire('input'); };
let out;
await import('./js/app.js');
await settle();
"""


def desk(tmp_path, body: str, answers: dict, hash_: str = "#/"):
    """Open Proof Desk at `hash_`, run `body` (which sets `out`), and return `out`."""
    folder = tmp_path / "desk"
    shutil.copytree(WEB / "js", folder / "js")
    (folder / "package.json").write_text('{"type": "module"}', "utf-8")
    (folder / "data.json").write_text(json.dumps({"answers": answers, "hash": hash_}), "utf-8")
    (folder / "run.mjs").write_text(f"{PAGE}\n{body}\nconsole.log(JSON.stringify(out)); process.exit(0);\n", "utf-8")
    done = subprocess.run([NODE, str(folder / "run.mjs")], capture_output=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def rows(*companies: dict) -> list[dict]:
    """GET /companies for these companies."""
    return [{"companies": [{"id": c["id"], "name": c["name"], "created_at": c["created_at"], "index": c["index"]["state"],
                            "documents": len(c["documents"]), "campaigns": 0} for c in companies]}]


@pytest.fixture
def two(client, tmp_path):  # noqa: F811
    """Alder Desk (indexed) and Birch Till (a document, no index) as the API describes them."""
    for brand in (ALDER, BIRCH):
        assert client.post("/companies", json={"name": brand.product}).status_code == 201
        source = pdf(tmp_path / "src" / brand.id / "handbook.pdf", [brand.facts[0]], list(brand.facts[1:]))
        add(client, f"/companies/{brand.product.lower().replace(' ', '-')}", "handbook.pdf", source.read_bytes())
    ingest(client, "/companies/alder-desk")
    return client.get("/companies/alder-desk").json(), client.get("/companies/birch-till").json()


@pytest.fixture
def answers(client, two):  # noqa: F811
    alder, birch = two
    none = [{"campaigns": [], "total": 0}]
    return {"GET /companies": [client.get("/companies").json()], "GET /health": [{"ok": True, "busy": False, "rag_index": True}],
            "GET /companies/alder-desk": [alder], "GET /companies/birch-till": [birch], "GET /campaigns?limit=50": none,
            "GET /campaigns?limit=50&company=alder-desk": none, "GET /campaigns?limit=50&company=birch-till": none}


# ---------- Proof Desk: labels, routes, checks ---------------------------------------------------
def test_the_page_calls_only_company_routes_the_api_has(client):  # noqa: F811
    source = (WEB / "js" / "api.js").read_text("utf-8")
    called = {re.sub(r"\$\{[^}]*\}", "{}", p) for p in re.findall(r"[`'](/companies[^`']*)[`']", source)}
    routes = {re.sub(r"\{[^}]*\}", "{}", p) for p in client.get("/openapi.json").json()["paths"]}
    assert len(called) == 7 and called == {r for r in routes if r.startswith("/companies")}


def test_the_company_is_kept_in_the_address_and_nothing_in_the_browser():
    source = "\n".join(p.read_text("utf-8") for p in (WEB / "js").rglob("*.js"))
    assert not re.search(r"localStorage|sessionStorage|document\.cookie", source)


@needs_node
def test_every_status_and_document_type_has_a_label(tmp_path):
    out = run_js(tmp_path, "format.js", "out = { status: m.STATUS, types: Object.keys(m.DOC_TYPES), running: m.isRunning({ status: 'interrupted' }) };")
    assert set(STATUSES) <= set(out["status"]) and out["status"]["interrupted"] == "Interrupted"
    assert out["types"] == list(DOC_TYPES) and out["running"] is False
    entries = [{"id": s, "created": None, "text": "", "status": s, "scoring": "pending", "lowest": None} for s in ("done", "interrupted")]
    found = run_js(tmp_path, "listing.js", """
      out = [m.STATUS_FILTERS.map(([k]) => k).includes('interrupted'), m.arrange(data, { ...m.DEFAULT_VIEW, status: 'interrupted' }).map((e) => e.id)];""", entries)
    assert found == [True, ["interrupted"]]
    assert ".state--interrupted" in (WEB / "css" / "app.css").read_text("utf-8")


@needs_node
def test_the_file_limits_are_the_apis(tmp_path):
    out = run_js(tmp_path, "checks.js", """
      out = { max: m.MAX_FILE, none: m.checkFile(undefined, 'pdf'), fits: m.checkFile({ name: 'a', size: m.MAX_FILE.pdf }, 'pdf'),
        over: ['pdf', 'logo', 'words'].map((k) => m.checkFile({ name: 'a', size: m.MAX_FILE[k] + 1 }, k)) };""")
    assert out["max"] == {"pdf": MAX_PDF_BYTES, "logo": MAX_LOGO_BYTES, "words": MAX_WORDS_BYTES}
    assert out["none"] == "Choose a file first." and out["fits"] == ""
    assert out["over"] == [f"a is over the {size} limit." for size in ("20 MB", "5 MB", "64 KB")]


# ---------- Proof Desk: picker, campaigns, form ----------------------------------------------------
@needs_node
def test_without_companies_the_picker_is_hidden_and_the_old_addresses_work(tmp_path):
    out = desk(tmp_path, """
      out = { hidden: picker.parentElement.hidden, list: shown() }; await go('#/new'); out.form = shown();
      button('Use an example brief').fire('click'); out.example = byId('request').value;""",
               {"GET /companies": [{"companies": []}], "GET /health": [{"ok": True, "busy": False, "rag_index": True}],
                "GET /campaigns?limit=50": [{"campaigns": [], "total": 0}]})
    assert out["hidden"] is True and "No campaigns yet" in out["list"]
    assert "your indexed brand documents" in out["form"] and out["example"] == ZENTROVA


@needs_node
def test_the_picker_changes_the_company_of_the_whole_page(tmp_path, answers):
    out = desk(tmp_path, """
      const bar = () => [location.hash, picker.value, ...document.querySelectorAll('[data-nav]').map((a) => a.attrs.href ?? '')];
      out = { hidden: picker.parentElement.hidden, options: picker.kids.map((o) => o.textContent), start: bar() };
      await pick('alder-desk'); out.alder = bar(); out.list = shown();
      await go('#/co/alder-desk/new'); await pick('birch-till'); out.birch = bar(); out.note = main.querySelector('.system').textContent;
      await pick(''); out.back = bar(); out.sent = sent.map(([k]) => k).filter((k) => k.includes('campaigns'));""", answers)
    assert out["hidden"] is False and out["options"] == ["Default documents", "Alder Desk", "Birch Till"]
    assert out["start"][:4] == ["#/", "", "#/", "#/new"]
    assert out["alder"][:4] == ["#/co/alder-desk/", "alder-desk", "#/co/alder-desk/", "#/co/alder-desk/new"]
    assert "No campaigns for Alder Desk yet" in out["list"]
    assert out["birch"][:2] == ["#/co/birch-till/new", "birch-till"] and out["back"][0] == "#/new"
    assert "The documents of Birch Till are not indexed yet. Build the index first." in out["note"]
    assert out["sent"] == ["GET /campaigns?limit=50", "GET /campaigns?limit=50&company=alder-desk"]     # never a mixed list


@needs_node
def test_a_brief_belongs_to_one_company_and_the_example_names_it(tmp_path, answers):
    made = {"id": "abc", "status": "running", "output_dir": "x"}
    out = desk(tmp_path, """
      button('Use an example brief').fire('click'); out = { example: byId('request').value };
      await type('request', 'A brief written for Alder'); await type('budget', '900');
      await pick('birch-till'); out.other = [byId('request').value, byId('budget').value];
      button('Use an example brief').fire('click'); out.otherExample = byId('request').value;
      await pick('alder-desk'); out.kept = [byId('request').value, byId('budget').value];
      await main.querySelector('form').fire('submit'); await settle(); out.hash = location.hash;
      out.sent = sent.find(([k]) => k === 'POST /campaigns')[1];""",
               {**answers, "POST /campaigns": [made]}, "#/co/alder-desk/new")
    assert out["example"] == ZENTROVA.replace("Zentrova Flow", "Alder Desk")
    assert out["otherExample"] == ZENTROVA.replace("Zentrova Flow", "Birch Till")
    assert out["other"] == ["", ""] and out["kept"] == ["A brief written for Alder", "900"]
    assert out["sent"]["company"] == "alder-desk" and out["sent"]["request"] == "A brief written for Alder"
    assert out["hash"] == "#/c/abc/overview"


@needs_node
def test_the_form_for_the_default_documents_sends_no_company(tmp_path, answers):
    out = desk(tmp_path, """await type('request', 'Launch a campaign for us'); await main.querySelector('form').fire('submit');
      out = sent.find(([k]) => k === 'POST /campaigns')[1];""",
               {**answers, "POST /campaigns": [{"id": "abc", "status": "running", "output_dir": "x"}]}, "#/new")
    assert out == {"request": "Launch a campaign for us", "max_rounds": 2, "research": True}


@needs_node
def test_a_late_answer_for_the_company_just_left_is_dropped(tmp_path, answers):
    slow = {"body": answers["GET /companies/alder-desk"][0], "wait": 150}
    out = desk(tmp_path, "location.hash = '#/co/alder-desk/setup'; await go('#/co/birch-till/setup'); await settle(300); out = [shown(), picker.value];",
               {**answers, "GET /companies/alder-desk": [slow]})
    assert "Birch Till" in out[0] and "Alder" not in out[0] and out[1] == "birch-till"


@needs_node
def test_the_campaign_list_and_page_come_from_the_api_and_name_the_company(tmp_path, client, answers):  # noqa: F811
    job = client.post("/campaigns", json={"request": ALDER.request, "company": "alder-desk", "research": False}).json()["id"]
    done = until(lambda: (v := client.get(f"/campaigns/{job}").json())["status"] != "running" and v or None)
    assert done["status"] == "done"
    stopped = {**done, "id": "old", "status": "interrupted", "request": "A run that was cut short", "platforms": [], "schedule": [],
               "error": "The API stopped while this campaign was running, so it did not finish. Start it again."}
    listed = client.get("/campaigns?company=alder-desk").json()
    listed["campaigns"].append({**listed["campaigns"][0], **{k: stopped[k] for k in ("id", "status", "request", "error")}})
    out = desk(tmp_path, """
      out = { rows: main.querySelectorAll('.campaign').map((r) => r.textContent), more: shown().includes('of 60 campaigns') };
      await go(`#/c/old/overview`); out.page = shown(); out.picker = picker.value; out.home = document.querySelector('[data-nav="home"]').attrs.href;""",
               {**answers, "GET /campaigns?limit=50&company=alder-desk": [{**listed, "total": 60}],
                f"GET /campaigns/{job}": [done], "GET /campaigns/old": [stopped]}, "#/co/alder-desk/")
    assert len(out["rows"]) == 2 and out["more"] is True
    assert ALDER.request in out["rows"][0] and "Complete" in out["rows"][0]
    assert "A run that was cut short" in out["rows"][1] and "Interrupted" in out["rows"][1]
    assert "Interrupted" in out["page"] and "Alder Desk" in out["page"] and "Start it again." in out["page"]
    assert "took" not in out["page"]        # its end is the restart, not how long it ran
    assert (out["picker"], out["home"]) == ("alder-desk", "#/co/alder-desk/")


@needs_node
def test_an_unknown_company_and_a_silent_api_are_said(tmp_path, answers):
    out = desk(tmp_path, "out = [shown()]; answers['GET /companies/birch-till'] = [{ status: 503, body: { detail: 'app.db is locked' } }]; await go('#/co/birch-till/'); out.push(shown());",
               answers, "#/co/nobody/")
    assert "There is no such company" in out[0]
    assert "app.db is locked" in out[1] and "keeps trying" in out[1]


# ---------- Proof Desk: companies and the company page ------------------------------------------------
@needs_node
def test_a_company_is_created_on_the_companies_page(tmp_path, answers, two):
    new = {**two[1], "id": "elm-co", "name": "Elm Co", "documents": []}
    out = desk(tmp_path, """
      out = { list: shown() }; const form = main.querySelector('form');
      await form.fire('submit'); out.empty = byId('company-said').textContent;
      byId('company-name').value = 'Alder Desk'; await form.fire('submit'); out.taken = byId('company-said').textContent;
      byId('company-name').value = ' Elm Co '; await form.fire('submit'); await settle(); out.hash = location.hash;
      out.sent = sent.filter(([k]) => k === 'POST /companies').map(([, b]) => b);""",
               {**answers, "POST /companies": [{"status": 409, "body": {"detail": "Alder Desk already exists (id alder-desk)"}}, new],
                "GET /companies/elm-co": [new]}, "#/companies")
    assert "Alder Desk1 document, 0 campaignsReady" in out["list"] and "Not indexed" in out["list"] and "no login" in out["list"]
    assert out["empty"] == "Write the name of the company first." and out["taken"] == "Alder Desk already exists (id alder-desk)"
    assert out["sent"] == [{"name": "Alder Desk"}, {"name": "Elm Co"}] and out["hash"] == "#/co/elm-co/setup"


@needs_node
def test_the_company_page_builds_an_index_and_shows_its_progress(tmp_path, answers, two):
    alder, birch = two

    def job(done, total, status="running"):
        view = copy.deepcopy(birch)
        view["index"]["job"] = {**alder["index"]["job"], "status": status, "chunks_done": done, "chunks_total": total}
        return view
    ready = job(120, 120, "done")
    ready["index"].update(state="ready", message="")
    ready["documents"][0]["status"] = "indexed"
    out = desk(tmp_path, """
      out = { before: shown(), steps: [] };
      const file = byId('doc-file'); file.files = [{ name: 'half.pdf', size: 5 }];
      byId('build').focus(); await byId('build').fire('click');
      for (let i = 0; i < 60; i += 1) {
        const now = main.querySelector('.index').textContent, bar = main.querySelector('progress');
        const step = [now, bar?.value ?? null, bar?.attrs.max ?? null, document.activeElement.id];
        if (JSON.stringify(out.steps.at(-1)) !== JSON.stringify(step)) out.steps.push(step);
        await settle(10); }
      out.after = shown(); out.same = byId('doc-file') === file && file.files.length; out.said = byId('announcer').textContent;
      out.builds = sent.filter(([k]) => k.startsWith('POST')).length;""",
               {**answers, "GET /companies/birch-till": [birch, job(0, 0), job(40, 120), ready],
                "POST /companies/birch-till/ingest": [job(0, 0)["index"]]}, "#/co/birch-till/setup")
    assert "The documents of Birch Till are not indexed yet. Build the index first." in out["before"]
    assert "handbook.pdfProduct facts2" in out["before"] and "Not indexedRemove" in out["before"]
    reading, counting, end = out["steps"]
    assert "Reading the documents" in reading[0] and reading[2] is None
    assert "40 of 120 chunks" in counting[0] and counting[1:3] == [40, "120"]
    assert "The index matches the documents" in end[0] and end[1] is None
    assert [s[3] for s in out["steps"]] == ["build"] * 3          # the keyboard stays where it was
    assert "IndexedRemove" in out["after"] and out["same"] == 1 and out["said"] == "The index is built" and out["builds"] == 1


@needs_node
@pytest.mark.parametrize("status, title", [("failed", "The last build failed."), ("interrupted", "The last build was interrupted.")])
def test_an_index_that_was_not_built_says_why(tmp_path, answers, two, status, title):
    view = copy.deepcopy(two[1])
    view["index"]["job"] = {**two[0]["index"]["job"], "status": status, "error": "The reason."}
    out = desk(tmp_path, "out = shown();", {**answers, "GET /companies/birch-till": [view]}, "#/co/birch-till/setup")
    assert f"{title}The reason." in out and "Build the index" in out


@needs_node
def test_uploads_send_the_file_and_show_what_the_api_said(tmp_path, answers, two):
    after = copy.deepcopy(two[1])
    after.update(logo=True, allowed_words=["seedlings"])
    new = {"document": {**two[1]["documents"][0], "file_name": "looks.pdf", "cited_as": "Looks", "pages": 3}, "empty_pages": 1, "index": two[1]["index"]}
    out = desk(tmp_path, """
      const send = async (label, id, name, size = 9) => { const f = main.querySelector(`form[aria-label="${label}"]`);
        byId(id).files = name ? [{ name, size }] : []; await f.fire('submit'); await settle(); return f.querySelectorAll('.note').map((n) => n.textContent); };
      out = { none: await send('Add document', 'doc-file', null), big: await send('Add document', 'doc-file', 'big.pdf', 21 * 1024 * 1024) };
      out.early = sent.filter(([k]) => k.startsWith('POST')).length;
      out.refused = await send('Add document', 'doc-file', 'scan.pdf');
      byId('doc-type').value = 'brand'; await byId('doc-type').fire('change'); out.help = byId('doc-type-help').textContent;
      out.added = await send('Add document', 'doc-file', 'looks.pdf');
      out.words = await send('Save words', 'words-file', 'words.txt'); out.logo = await send('Save logo', 'logo-file', 'mark.png');
      out.src = main.querySelector('.logo').attrs.src; out.list = main.querySelector('.words').textContent;
      out.sent = sent.filter(([k]) => k.startsWith('POST'));""",
               {**answers, "GET /companies/birch-till": [two[1], after],
                "POST /companies/birch-till/documents": [{"status": 422, "body": {"detail": "scan.pdf has no text that can be read"}}, new],
                "POST /companies/birch-till/allowed-words": [{"allowed_words": ["free", "seedlings"], "no_effect": ["free"]}],
                "POST /companies/birch-till/logo": [{"logo": True}]}, "#/co/birch-till/setup")
    assert out["none"] == ["Choose a file first."] and out["big"] == ["big.pdf is over the 20 MB limit."] and out["early"] == 0
    assert out["refused"] == ["scan.pdf has no text that can be read"] and out["help"] == "Style and voice rules."
    assert out["added"] == ["looks.pdf was added: 3 pages, cited as [Looks, Page X]. Build the index to use it.",
                            "1 of 3 pages has no readable text and will not be used."]
    assert out["words"][1] == "Still only allowed in a cited line: free." and out["list"] == "seedlings"
    assert out["src"].startswith("/companies/birch-till/logo?v=")
    assert out["sent"][1] == ["POST /companies/birch-till/documents", {"file": "looks.pdf", "type": "brand"}]


@needs_node
def test_a_document_is_removed_only_after_a_second_click(tmp_path, answers, two):
    gone = copy.deepcopy(two[0])
    gone["documents"] = []
    gone["index"].update(state="no_documents", message="Alder Desk has no documents. Add a PDF first.")
    path = f"DELETE /companies/alder-desk/documents/{two[0]['documents'][0]['id']}"
    out = desk(tmp_path, """
      const b = button('Remove'); const tries = () => sent.filter(([k]) => k.startsWith('DELETE')).length;
      await b.fire('click'); out = [[b.textContent, tries()]]; await b.fire('blur'); out.push([b.textContent, tries()]);
      await b.fire('click'); await b.fire('click'); await settle(); out.push([shown(), tries()]); out.push(byId('build').disabled);""",
               {**answers, "GET /companies/alder-desk": [two[0], gone], path: [{"removed": 1, "index": gone["index"]}]}, "#/co/alder-desk/setup")
    assert out[0] == ["Remove it?", 0] and out[1] == ["Remove", 0]
    assert out[2][1] == 1 and "handbook.pdf was removed. Build the index again" in out[2][0] and out[3] is True


@needs_node
def test_names_from_the_api_are_shown_as_text(tmp_path, answers, two):
    odd = {**copy.deepcopy(two[0]), "name": "<img src=x onerror=alert(1)>"}
    out = desk(tmp_path, "out = [shown().includes('<img src=x'), main.querySelectorAll('img').length];",
               {**answers, "GET /companies/alder-desk": [{**odd, "logo": False}]}, "#/co/alder-desk/setup")
    assert out == [True, 0]


# ---------- Streamlit --------------------------------------------------------------------------------
def test_streamlit_runs_the_chosen_company_and_keeps_the_campaigns_apart(client, two, monkeypatch):  # noqa: F811
    from streamlit.testing.v1 import AppTest
    import streamlit as st

    zentrova_defaults()
    posted, down = [], []

    def get(url, timeout=None):
        if down:
            raise requests.ConnectionError("down")
        return to_requests(client.get(url.replace("http://localhost:8000", "")))

    def post(url, json=None, timeout=None):
        posted.append(json)
        return to_requests(client.post(url.replace("http://localhost:8000", ""), json=json))

    monkeypatch.delenv("CAMPAIGNFORGE_API_URL", raising=False)
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    st.cache_data.clear()
    at = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=60).run()

    def generate():
        at.checkbox[0].uncheck()
        at.button[0].click().run()
        for _ in range(60):
            if any("· done" in s.value for s in at.subheader):
                return posted[-1]
            at.run()
        raise AssertionError("not done")

    assert at.selectbox[0].options == ["Default documents", "Alder Desk", "Birch Till"] and at.text_area[0].value == ZENTROVA
    at.selectbox[0].select("alder-desk").run()
    assert at.text_area[0].value == ALDER.request.replace(ALDER.product, "Alder Desk") and not at.warning
    assert generate()["company"] == "alder-desk"
    mine = next(s.value for s in at.subheader if s.value.startswith("Campaign "))

    at.selectbox[0].select("birch-till").run()
    assert not at.subheader and "Birch Till cannot start a campaign: its documents are not indexed yet." in at.warning[0].value
    assert "Birch Till" in at.text_area[0].value and "Proof Desk" in at.warning[0].value
    at.button[0].click().run()                    # the API has the last word
    assert "not indexed yet" in at.error[0].value and not at.subheader

    at.selectbox[0].select(None).run()
    assert at.text_area[0].value == ZENTROVA and not at.subheader
    assert "company" not in generate()
    at.selectbox[0].select("alder-desk").run()
    assert any(s.value == mine for s in at.subheader) and not at.exception

    down.append(1)                                # a silent API never turns the page into the default one
    at.session_state["companies"] = (0.0, at.session_state["companies"][1])
    at.run()
    assert at.selectbox[0].value == "alder-desk" and "Cannot reach the API" in at.error[0].value


# ---------- Docker files and README ----------------------------------------------------------------------
def test_docker_serves_proof_desk_from_one_process_on_this_computer_only():
    """What the files say; that the image builds and runs needs Docker."""
    command = json.loads(instructions()[-1].removeprefix("CMD "))
    assert command[:4] == ["python", "-m", "uvicorn", "ui.server:app"]
    assert not {"--workers", "--reload"} & set(command)
    api, ui = COMPOSE.split("\n  ui:\n")
    assert "command:" not in api                  # the image's own command
    assert re.findall(r'^ +- "([\d.:]+)"$', api, re.M) == ["127.0.0.1:8000:8000"]
    assert re.findall(r'^ +- "([\d.:]+)"$', ui, re.M) == ["127.0.0.1:8501:8501"]
    assert "- ./outputs:/app/outputs" in api and ".env" in IGNORE and ".env" not in IGNORE[IGNORE.index("!.env.example") + 1:]
    assert not re.search(r"^[^#]*(--workers|--reload)", COMPOSE, re.M)


def test_the_readme_covers_the_companies_and_the_limits(client):  # noqa: F811
    for path in ("/companies", "/companies/ID/documents", "/companies/ID/logo", "/companies/ID/allowed-words", "/companies/ID/ingest"):
        assert path in README and path.replace("ID", "{company_id}") in client.get("/openapi.json").json()["paths"]
    assert "command line only for now" not in README and "Docker runs Streamlit, not Proof Desk" not in README
    limits = README.split("## 6. Honest limits")[1].split("## 7. Tests")[0]
    for text in ("no login", "demo or internal use only", 'crashed command-line run stays "running"', "One API process per",
                 "does not wait for the API", "cannot be written when a job ends",
                 "The CLI records only company runs in `app.db`; default CLI runs don't appear in the campaign list"):
        assert text in limits, text
