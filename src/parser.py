import pretty_midi
import numpy as np

class MIDIParser:
    def __init__(self, target_drum_resolution=128):
        self.target_drum_resolution = target_drum_resolution

    def parse_midi_file(self, file_path):
        """
        Зчитує MIDI-файл та повертає списки нот для гітари та барабанів.
        """
        try:
            midi_data = pretty_midi.PrettyMIDI(file_path)
        except Exception as e:
            # Мовчки пропускаємо біті або нечитабельні файли без крашу
            return [], []

        guitar_notes = []
        drum_notes = []

        try:
            for instrument in midi_data.instruments:
                if instrument.is_drum:
                    for note in instrument.notes:
                        drum_notes.append({
                            'pitch': note.pitch,
                            'velocity': note.velocity,
                            'start': note.start,
                            'end': note.end
                        })
                else:
                    for note in instrument.notes:
                        guitar_notes.append({
                            'pitch': note.pitch,
                            'velocity': note.velocity,
                            'start': note.start,
                            'end': note.end
                        })
        except Exception:
            return [], []

        return guitar_notes, drum_notes

    def quantize_notes(self, notes, subdivision=16, bpm=120):
        if not notes:
            return []

        seconds_per_beat = 60.0 / bpm
        seconds_per_step = seconds_per_beat / (subdivision / 4)

        quantized = []
        for note in notes:
            step_start = round(note['start'] / seconds_per_step)
            step_end = round(note['end'] / seconds_per_step)
            
            if step_end <= step_start:
                step_end = step_start + 1

            quantized.append({
                'pitch': note['pitch'],
                'velocity': note['velocity'],
                'step_start': step_start,
                'step_end': step_end
            })

        return quantized