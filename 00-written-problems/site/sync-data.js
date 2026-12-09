#!/usr/bin/env node
'use strict';

/* Regenerate site/data.js from ../questions.jsonl.
   The generated mirror lets index.html open directly from disk (file://),
   where browsers block fetch of local files. Run after every bank edit. */

var fs = require('fs');
var path = require('path');

var siteDir = __dirname;
var bankPath = path.join(siteDir, '..', 'questions.jsonl');
var outPath = path.join(siteDir, 'data.js');

var text;
try {
  text = fs.readFileSync(bankPath, 'utf8');
} catch (err) {
  console.error('sync-data: cannot read ' + bankPath + ': ' + err.message);
  process.exit(1);
}

var records = [];
var lines = text.split(/\r?\n/);
for (var i = 0; i < lines.length; i++) {
  var line = lines[i].trim();
  if (!line) continue;
  try {
    records.push(JSON.parse(line));
  } catch (err) {
    console.error('sync-data: questions.jsonl:' + (i + 1) + ': invalid JSON (' + err.message + ')');
    process.exit(1);
  }
}

if (!records.length) {
  console.error('sync-data: questions.jsonl has no records');
  process.exit(1);
}

fs.writeFileSync(outPath, 'window.ONIA_QUESTIONS = ' + JSON.stringify(records, null, 0) + ';\n');
console.log('sync-data: wrote ' + records.length + ' records to ' + outPath);
