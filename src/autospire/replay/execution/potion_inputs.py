"""Submit every potion input at its source window, before consuming its effects."""

from .boundaries import native_effects_drained


class PotionInputs:
    def __init__(self, logs, input_order):
        self.logs, self.order = logs, input_order
        self.active = []
        self.consumed = set()
        self.handled = set()
        self.explicit_completions = {}
        self.ambiguous_starts = set()
        pending = {}

        def close(window):
            starts, completions = window
            if len(starts) == len(completions) == 1:
                self.explicit_completions[starts[0]] = completions[0]
            elif completions:
                self.ambiguous_starts.update(starts)

        for index, row in enumerate(logs):
            kind = row.get('t') if isinstance(row.get('t'), str) else None
            if kind in {None, 'header', 'room', 'room_exit', 'act', 'resume', 'replay_resume', 'gap', 'end'}:
                for window in pending.values():
                    close(window)
                pending.clear()
            if kind == 'potion_start':
                kind = row.get('id')
                window = pending.get(kind)
                if window is not None and window[1]:
                    close(window)
                    window = None
                if window is None:
                    window = pending[kind] = ([], [])
                window[0].append(index)
            elif kind == 'potion_used':
                window = pending.get(row.get('id'))
                if window is not None:
                    window[1].append(index)
        for window in pending.values():
            close(window)

    def _submit(self, run, generator, kind):
        try:
            source_index, completion_index, command = next(generator)
        except StopIteration:
            return False
        source = self.logs[source_index]
        entry = self.order.prepare(
            source_index, operation='potion_discard' if kind == 'discard' else 'potion',
            submit_before_index=run.index, completion_index=completion_index,
            parameters={k: source[k] for k in ('id', 'target_cid', 'target', 'potion_index')
                        if k in source},
        )
        run.inputs.act(run, command.prefix, source_input=entry, **command.options)
        run.potions.active_input = entry
        try:
            next(generator)
        except StopIteration:
            pass
        else:
            raise ValueError('potion input produced multiple submissions')
        self.active.append((entry, kind))
        return True

    def submit_due(self, run):
        """Called after guarding prior windows, before interpreting current effects."""
        if run.index in self.handled:
            return True
        if run.t == 'potion_start':
            run.check(run.index not in self.ambiguous_starts, 'ambiguous explicit potion completion')
            completion = self.explicit_completions.get(run.index)
            self._submit(
                run,
                run.potions.prepare_explicit_input(
                    run, run.index if completion is None else completion
                ),
                'explicit_missing' if completion is None else 'explicit',
            )
            self.handled.add(run.index)
            return True
        if run.t == 'potion_dropped' and 'round' in run.state:
            self._submit(run, run.potions.prepare_discard_input(run), 'discard')
            self.handled.add(run.index)
            return True
        # A source marker belonging to a submitted input is evidence, never a
        # second invocation. Its ordinary runtime consumer validates the result.
        completing = any(entry.completion_index == run.index for entry, _ in self.active)
        if run.t == 'potion_used' and not completing and run.recorder_version == 6:
            if run.e.get('id') == 'ENERGY_POTION':
                self._submit(run, run.potions.prepare_energy_input(run), 'energy')
                self.handled.add(run.index)
                return True
        if run.potions.inputs_idle(run):
            if self._submit(run, run.effect_potion.prepare_input(run), 'effect'):
                return None
            if self._submit(run, run.potions.prepare_power_input(run), 'power'):
                return None
            if run.t == 'pick' and run.e.get('selector') == 'human':
                self._submit(run, run.potions.prepare_selection_input(run), 'selection')
        return None

    def after_source(self, run):
        """Source completion and native draining are distinct; effect suffixes may linger."""
        for entry, kind in tuple(self.active):
            if kind == 'explicit_missing':
                continue
            if entry.completion_index != run.index or entry.key in self.consumed:
                continue
            if run.potions.recorded_selection is not None:
                run.check(native_effects_drained(run),
                          'recorded selection potion has unconsumed native effects')
                run.potions.complete_recorded_selection(run)
            self.order.consume_source(entry, at_index=run.index)
            self.consumed.add(entry.key)
            if kind == 'effect':
                # Its proven window, including callbacks after this marker,
                # retains sole responsibility for native completion.
                self.active.remove((entry, kind))
        self.finish_drained(run)

    def finish_drained(self, run, *, before_source=False):
        """Close consumed inputs only after their available native evidence drains."""
        if not self.active or not native_effects_drained(run):
            return
        for entry, kind in tuple(self.active):
            if entry.key not in self.consumed:
                continue
            if kind in {'power', 'selection', 'energy'} and getattr(run.potions, kind) is not None:
                continue
            if kind == 'explicit' and (
                run.potions.energy is not None
                or any(start['id'] == self.logs[entry.source_index].get('id')
                       for start in run.potions.explicit_starts)
            ):
                continue
            if any(child.parent == entry.key for child in self.order.pending()):
                continue
            self.order.finish_effects(entry, at_index=run.index, before_source=before_source)
            if run.potions.prompt_parent == entry:
                run.potions.prompt_parent = None
            self.active.remove((entry, kind))
