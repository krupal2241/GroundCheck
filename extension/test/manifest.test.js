import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const manifest = JSON.parse(readFileSync(join(root, "manifest.json"), "utf8"));

test("minimum permissions, and the only host is the local server", () => {
  assert.equal(manifest.manifest_version, 3);
  assert.deepEqual(
    [...manifest.permissions].sort(),
    ["activeTab", "contextMenus", "scripting", "sidePanel", "storage"],
  );
  assert.deepEqual(manifest.host_permissions, ["http://127.0.0.1/*"]);
  assert.equal(manifest.content_scripts, undefined);
  assert.equal(manifest.web_accessible_resources, undefined);
  assert.equal(manifest.externally_connectable, undefined);
});

test("the content security policy allows only own scripts and the loopback server", () => {
  const csp = manifest.content_security_policy.extension_pages;
  assert.match(csp, /script-src 'self'/);
  assert.match(csp, /connect-src http:\/\/127\.0\.0\.1:\*/);
  assert.doesNotMatch(csp, /unsafe|https?:\/\/(?!127\.0\.0\.1)|\*\s*;/);
});

test("the fixed extension id matches the id the server allows by default", () => {
  const der = Buffer.from(manifest.key, "base64");
  const hex = createHash("sha256").update(der).digest("hex").slice(0, 32);
  const id = [...hex].map((c) => String.fromCharCode(97 + parseInt(c, 16))).join("");
  const api = readFileSync(join(root, "..", "src", "groundcheck", "check", "api.py"), "utf8");
  assert.match(api, new RegExp(`BUNDLED_EXTENSION_ID = "${id}"`));
});

test("no remote code, no analytics, no eval in any extension file", () => {
  const files = [];
  const walk = (dir) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (entry.name === "test" || entry.name === "node_modules") continue;
      const full = join(dir, entry.name);
      if (entry.isDirectory()) walk(full);
      else files.push(full);
    }
  };
  walk(root);
  for (const file of files.filter((f) => /\.(js|html|css|json)$/.test(f))) {
    const text = readFileSync(file, "utf8");
    assert.doesNotMatch(text, /\beval\(|new Function\(|innerHTML|document\.write/, file);
    if (!file.endsWith("manifest.json")) {
      const urls = text.match(/https?:\/\/[^\s"'`)]+/g) ?? [];
      for (const url of urls) {
        assert.match(url, /^http:\/\/127\.0\.0\.1/, `${file} mentions ${url}`);
      }
    }
  }
});

test("every file the manifest and the pages name exists", () => {
  const names = [manifest.background.service_worker, manifest.side_panel.default_path,
    manifest.options_page];
  for (const name of names) assert.ok(readFileSync(join(root, name)), name);
  for (const page of ["panel.html", "options.html"]) {
    const html = readFileSync(join(root, page), "utf8");
    for (const [, src] of html.matchAll(/(?:src|href)="([^"#]+\.(?:js|css))"/g)) {
      assert.ok(readFileSync(join(root, src)), `${page} -> ${src}`);
    }
    assert.doesNotMatch(html, /\son[a-z]+=|<script(?![^>]*src=)/i, `${page} has inline script`);
  }
});
