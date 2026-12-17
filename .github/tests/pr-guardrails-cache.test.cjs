const assert = require('node:assert/strict');
const fs = require('node:fs');
const { test } = require('node:test');

const workflow = '.github/workflows/pr-guardrails.yml';

// Keep this test independent of optional runtimes on self-hosted CI workers.
function githubScript(source) {
  const lines = source.split(/\r?\n/);
  const actionLine = lines.findIndex(line => /^\s*uses:\s*actions\/github-script@/.test(line));
  assert.notEqual(actionLine, -1, 'PR guardrail github-script action is present');
  const actionIndent = lines[actionLine].match(/^\s*/)[0].length;
  const withLine = lines.findIndex((line, index) => index > actionLine && line.trim() === 'with:' && line.match(/^\s*/)[0].length === actionIndent);
  assert.notEqual(withLine, -1, 'github-script action has a with block');
  const scriptLine = lines.findIndex((line, index) => index > withLine && line.trim() === 'script: |' && line.match(/^\s*/)[0].length === actionIndent + 2);
  assert.notEqual(scriptLine, -1, 'github-script action has a literal script block');
  const bodyIndent = actionIndent + 4;
  const body = [];
  for (let index = scriptLine + 1; index < lines.length; index++) {
    const line = lines[index];
    if (line.trim() === '') {
      body.push('');
      continue;
    }
    const indent = line.match(/^\s*/)[0].length;
    if (indent < bodyIndent) break;
    body.push(line.slice(bodyIndent));
  }
  return body.join('\n');
}

const script = githubScript(fs.readFileSync(workflow, 'utf8'));
const runGuardrails = new Function('context', 'github', 'core', 'return (async () => {\n' + script + '\n})();');

test('extracts the guardrail script from YAML without an external Ruby runtime', () => {
  const fixture = ['jobs:', '  test:', '    steps:', '      - name: guardrail', '        uses: actions/github-script@v7', '        with:', '          script: |', '            const value = 1;', '              if (value) {', '                return value;', '              }', '      - name: next', '        run: echo done'].join('\r\n');
  assert.equal(githubScript(fixture), 'const value = 1;\n  if (value) {\n    return value;\n  }');
});

async function classify(files, changedFiles = files.length, baseRef = 'main', state = 'open') {
  const result = { added: [] };
  const context = {
    repo: { owner: 'owner', repo: 'repo' },
    payload: {
      repository: { id: 2 },
      workflow_run: { pull_requests: [{ number: 1, base: { repo: { id: 2 } } }] },
    },
  };
  const pr = { number: 1, state, base: { ref: baseRef }, changed_files: changedFiles };
  const pulls = { get: async () => ({ data: pr }), listFiles() {} };
  const issues = {
    listComments() {},
    addLabels: async ({ labels }) => { result.added = labels; },
    removeLabel: async ({ name }) => { result.removed = name; },
    createComment: async ({ body }) => { result.summary = body; },
  };
  await runGuardrails(context, {
    rest: { pulls, issues },
    paginate: async endpoint => endpoint === pulls.listFiles ? files : [],
  });
  return result;
}

const cache = 'crates/larp-gpu/src/shader_cache.rs';
test('a closed explicitly associated PR receives no label changes or comment', async () => {
  const result = await classify([{ filename: cache }], 1, 'main', 'closed');
  assert.deepEqual(result, { added: [] });
});

for (const [name, file, affectsCache] of [
  ['GPU shader cache implementation', { filename: cache }, true],
  ['implementation renamed away', { filename: 'moved.rs', previous_filename: cache }, true],
  ['shader translator', { filename: 'crates/larp-shader/src/lib.rs' }, true],
  ['replacement shader', { filename: 'shaders/replace/example.hlsl' }, true],
  ['similarly named GPU file', { filename: cache + '.bak' }, false],
]) {
  test(name, async () => {
    const { added, removed, summary } = await classify([file]);
    assert.deepEqual(added, [affectsCache ? 'cache:shader-change' : 'cache:none']);
    assert.equal(removed, affectsCache ? 'cache:none' : 'cache:shader-change');
    assert.match(summary, affectsCache ? /\*\*PARTIAL or FULL\*\*/ : /`NONE`/);
  });
}

test('incomplete file list leaves unknown cache impact for review', async () => {
  const { added, removed, summary } = await classify([{ filename: 'README.md' }], 2);
  assert.deepEqual(added, []);
  assert.equal(removed, 'cache:none');
  assert.match(summary, /classify the cache impact manually/);
});

test('a known shader change is sufficient even if more files are missing', async () => {
  const { added, removed, summary } = await classify([{ filename: cache }], 2);
  assert.deepEqual(added, ['cache:shader-change']);
  assert.equal(removed, 'cache:none');
  assert.match(summary, /\*\*PARTIAL or FULL\*\*/);
});

for (const [name, protectedPath, expectedGate] of [
  ['pipeline blobs', 'crates/larp-gpu/src/pipeline/blobs.rs', '**Review gate:**'],
  ['GitHub configuration', '.github/workflows/ci.yml', '**Security gate:**'],
]) {
  test(name + ' requires admin review when renamed away', async () => {
    const { summary } = await classify([{ previous_filename: protectedPath, filename: 'moved.txt' }]);
    assert.ok(summary.includes(expectedGate));
  });
}

test('a file renamed out of linux keeps the linux-proton label', async () => {
  const { added } = await classify([{ filename: 'scripts/setup.sh', previous_filename: 'linux/setup.sh' }]);
  assert.ok(added.includes('linux-proton'));
});

for (const filename of ['linux/run.sh', 'flake.nix', 'flake.lock', 'devenv.nix', 'devenv.yaml', 'devenv.lock', '.envrc', 'docs/linux.md']) {
  test(filename + ' gets the linux-proton label', async () => {
    const { added } = await classify([{ filename }]);
    assert.ok(added.includes('linux-proton'));
  });
}

for (const filename of ['docs/linux.md.bak', 'docs/faq.md', 'tools/flake.nix', 'README.md']) {
  test(filename + ' does not get the linux-proton label', async () => {
    const { added } = await classify([{ filename }]);
    assert.ok(!added.includes('linux-proton'));
  });
}

test('the linux-proton label goes by path, not by base branch', async () => {
  const { added } = await classify([{ filename: 'README.md' }], 1, 'linux-test');
  assert.ok(!added.includes('linux-proton'));
});

test('an incomplete file list requires both admin reviews for unreported paths', async () => {
  const changes = [
    { filename: 'README.md' },
    { filename: 'crates/larp-gpu/src/pipeline/blobs.rs' },
    { filename: '.github/workflows/ci.yml' },
  ];
  const { summary } = await classify(changes.slice(0, 1), changes.length);
  assert.match(summary, /\*\*Review gate:\*\*.*admin review.*pipeline\/blobs/);
  assert.match(summary, /\*\*Security gate:\*\*.*admin review.*\.github\//);
});

const local = { number: 3, base: { repo: { id: 2 } } };
const upstream = { number: 17, base: { repo: { id: 1 } } };
const head = { sha: 'abc', ref: 'topic', repo: { id: 2 } };

async function selectedPR(associations, open = [], repository = { id: 2 }) {
  const result = [];
  const context = {
    repo: { owner: 'fork', repo: 'example' },
    payload: {
      repository,
      workflow_run: {
        head_sha: head.sha, head_branch: head.ref, head_repository: head.repo, pull_requests: associations,
      },
    },
  };
  // Stop at the first PR lookup. These tests exercise selection without labeling or commenting.
  const selected = new Error('selected PR');
  const pulls = {
    list() {},
    get({ owner, repo, pull_number }) {
      assert.deepEqual([owner, repo], ['fork', 'example']);
      result.push(pull_number);
      throw selected;
    },
  };
  const github = {
    rest: { pulls },
    paginate: async (endpoint, params) => {
      assert.equal(endpoint, pulls.list);
      assert.deepEqual([params.owner, params.repo, params.state], ['fork', 'example', 'open']);
      return open;
    },
  };
  try {
    await runGuardrails(context, github, { info() {} });
  } catch (error) {
    if (error !== selected) throw error;
  }
  return result;
}

test('an upstream association before the fork PR still selects the fork PR', async () => {
  assert.deepEqual(await selectedPR([upstream, local]), [local.number]);
});

test('a missing local association uses the unique matching open head in the fork', async () => {
  const open = [
    { number: 5, head: { ...head, ref: 'other' } },
    { number: 6, head: { ...head, repo: { id: 7 } } },
    { number: 8, head },
  ];
  assert.deepEqual(await selectedPR([upstream], open), [8]);
  assert.deepEqual(await selectedPR([], open), [8]);
});

test('unmatched or ambiguous local heads produce no PR lookup', async () => {
  assert.deepEqual(await selectedPR([upstream]), []);
  assert.deepEqual(await selectedPR([], [{ number: 4, head }, { number: 8, head }]), []);
});

test('missing repository identity falls back to an open PR in this repository', async () => {
  const unscoped = { number: 12 };
  assert.deepEqual(await selectedPR([unscoped], [{ number: 8, head }], null), [8]);
  assert.deepEqual(await selectedPR([unscoped], [], {}), []);
});

test('multiple explicit local PRs never select an unrelated PR with the same head', async () => {
  const otherLocal = { ...local, number: 4 };
  assert.deepEqual(await selectedPR([local, otherLocal], [{ number: 8, head }]), []);
});
