import assert from 'node:assert/strict';
import test from 'node:test';
import { verifyScriptPaths } from './script-paths.mjs';

const uri = 'res://addons/mega_text/MegaLabel.cs';
const moved = 'res://wrong/mega_text/MegaLabel.cs';
const native = new Map([[uri, 'MegaLabel']]);
const scene = (declaration, binding) => [{ path: 'shop.tscn', scripts: [declaration],
  bindings: [{ kind: 'script', node: 'Title', target: binding }] }];

test('同名 C# 文件换目录时检测声明和节点绑定', () => {
  assert.equal(verifyScriptPaths(native, scene(uri, uri)).csharp.distinctPaths, 1);
  assert.throws(() => verifyScriptPaths(native, scene(moved, moved)), /Unregistered ScriptPath in shop\.tscn:/);
  assert.throws(() => verifyScriptPaths(native, scene(uri, moved)), /Unregistered ScriptPath in shop\.tscn>Title:/);
});

test('注册到程序集的脚本也必须在该场景声明后才能绑定', () => {
  const other = 'res://src/Core/Localization/LocTextLabel.cs';
  const registered = new Map([...native, [other, 'LocTextLabel']]);
  assert.throws(() => verifyScriptPaths(registered, scene(uri, other)), /Undeclared Script binding/);
});

test('已声明的 GDScript 独立计数', () => {
  const gd = 'res://scenes/backgrounds/little_light_script.gd';
  const report = verifyScriptPaths(native, scene(gd, gd));
  assert.deepEqual(report.gdscript, { declarations: 1, nodeBindings: 1, paths: [gd] });
  assert.equal(report.csharp.distinctPaths, 0);
});
