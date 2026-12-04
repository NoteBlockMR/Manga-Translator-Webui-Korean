"""Observe whole-device memory and Ollama allocations; never call them identical."""
import threading
import time
import os

import httpx

from .config import OLLAMA_URL


class WindowsGpuCounters:
    """WDDM dedicated/shared usage across adapters, including Vulkan allocations."""
    def __init__(self):
        import ctypes as c
        self.c = c
        self.api = c.WinDLL('pdh.dll')
        handle, dword = c.c_void_p, c.c_uint32
        self.api.PdhOpenQueryW.argtypes = [c.c_wchar_p, c.c_size_t, c.POINTER(handle)]
        self.api.PdhAddEnglishCounterW.argtypes = [handle, c.c_wchar_p, c.c_size_t, c.POINTER(handle)]
        self.api.PdhCollectQueryData.argtypes = [handle]
        self.api.PdhGetFormattedCounterArrayW.argtypes = [handle, dword, c.POINTER(dword), c.POINTER(dword), c.c_void_p]
        self.api.PdhCloseQuery.argtypes = [handle]
        class ValueUnion(c.Union):
            _fields_ = [('large', c.c_int64), ('double', c.c_double), ('long', c.c_int32)]
        class Value(c.Structure):
            _fields_ = [('status', dword), ('value', ValueUnion)]
        class Item(c.Structure):
            _fields_ = [('name', c.c_wchar_p), ('formatted', Value)]
        self.item = Item
        self.query = handle()
        self.check(self.api.PdhOpenQueryW(None, 0, c.byref(self.query)))
        self.counters = {}
        try:
            for key, label in [('dedicated', 'Dedicated Usage'), ('shared', 'Shared Usage')]:
                counter = handle()
                self.check(self.api.PdhAddEnglishCounterW(self.query,
                    '\\GPU Adapter Memory(*)\\'+label, 0, c.byref(counter)))
                self.counters[key] = counter
            self.check(self.api.PdhCollectQueryData(self.query))
        except Exception:
            self.close()
            raise

    @staticmethod
    def check(status):
        if status:
            raise OSError(f'Windows GPU counter error 0x{status & 0xffffffff:08x}')

    def values(self, counter):
        c = self.c
        size, count = c.c_uint32(), c.c_uint32()
        status = self.api.PdhGetFormattedCounterArrayW(counter, 0x400, c.byref(size), c.byref(count), None)
        if status & 0xffffffff != 0x800007d2:
            self.check(status)
        buffer = c.create_string_buffer(size.value)
        self.check(self.api.PdhGetFormattedCounterArrayW(counter, 0x400, c.byref(size), c.byref(count), buffer))
        items = c.cast(buffer, c.POINTER(self.item))
        return {items[index].name: max(0, int(items[index].formatted.value.large))
                for index in range(count.value) if items[index].formatted.status in (0, 1)}

    def sample(self):
        self.check(self.api.PdhCollectQueryData(self.query))
        return {key: self.values(counter) for key, counter in self.counters.items()}

    def close(self):
        if self.query:
            self.api.PdhCloseQuery(self.query)
            self.query = self.c.c_void_p()


class MemoryTrace:
    def __init__(self, model, track_ollama=True):
        self.model = model
        self.track_ollama = track_ollama
        self.stop_event = threading.Event()
        self.thread = None
        self.torch = None
        self.windows = None
        self.data = dict(model=model, samples=0, gpu_name='', total_bytes=None,
                         baseline_used_bytes=None, peak_used_bytes=None,
                         after_used_bytes=None, model_vram_bytes=None, peak_shared_bytes=None,
                         memory_source='', errors=[])

    def error(self, message):
        if message not in self.data['errors']:
            self.data['errors'].append(message)

    def device_sample(self):
        if self.windows is not None:
            try:
                values = self.windows.sample()
                used = sum(values['dedicated'].values())
                self.data['adapters'] = values
                self.data['memory_source'] = 'windows_wddm_all_adapters'
                self.data['peak_used_bytes'] = max(self.data['peak_used_bytes'] or 0, used)
                self.data['peak_shared_bytes'] = max(self.data['peak_shared_bytes'] or 0, sum(values['shared'].values()))
                self.data['samples'] += 1
                return used
            except Exception as exc:
                self.error('WDDM memory unavailable: '+str(exc))
                return None
        if self.torch is None or os.name == 'nt':
            return None
        try:
            free, total = self.torch.cuda.mem_get_info(0)
            used = int(total-free)
            self.data['memory_source'] = 'device_mem_get_info'
            self.data['total_bytes'] = int(total)
            self.data['peak_used_bytes'] = max(self.data['peak_used_bytes'] or 0, used)
            self.data['samples'] += 1
            return used
        except Exception as exc:
            self.error('Whole-device memory unavailable: '+str(exc))
            return None

    def model_sample(self, client):
        if not self.track_ollama:
            return
        try:
            response = client.get(f'{OLLAMA_URL}/api/ps')
            response.raise_for_status()
            for item in response.json().get('models', []):
                if self.model in (item.get('name'), item.get('model')):
                    value = item.get('size_vram')
                    if isinstance(value, int):
                        self.data['model_vram_bytes'] = max(self.data['model_vram_bytes'] or 0, value)
                        self.data['model_context_length'] = item.get('context_length')
        except Exception as exc:
            self.error('Ollama allocation unavailable: '+str(exc))

    def run(self):
        with httpx.Client(timeout=.8, trust_env=False) as client:
            next_model_sample = 0.
            while not self.stop_event.is_set():
                self.device_sample()
                if time.monotonic() >= next_model_sample:
                    self.model_sample(client)
                    next_model_sample = time.monotonic()+1
                self.stop_event.wait(.2)

    def __enter__(self):
        if os.name == 'nt':
            try:
                self.windows = WindowsGpuCounters()
            except Exception as exc:
                self.error('WDDM memory unavailable: '+str(exc))
        try:
            import torch
            if torch.cuda.is_available():
                self.torch = torch
                self.data['gpu_name'] = torch.cuda.get_device_name(0)
                self.data['total_bytes'] = int(torch.cuda.get_device_properties(0).total_memory)
            else:
                self.error('Whole-device monitoring requires GPU-enabled PyTorch.')
        except Exception as exc:
            self.error('GPU monitoring unavailable: '+str(exc))
        self.data['baseline_used_bytes'] = self.device_sample()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop_event.set()
        self.thread.join(timeout=3)
        self.device_sample()
        with httpx.Client(timeout=1, trust_env=False) as client:
            self.model_sample(client)

    def after_release(self):
        # WDDM counters update asynchronously after an Ollama runner exits.
        until = time.monotonic()+2
        while True:
            self.data['after_used_bytes'] = self.device_sample()
            if time.monotonic() >= until:
                break
            time.sleep(.25)
        self.data['release_observation_seconds'] = 2
        if self.windows is not None:
            self.windows.close()
        return dict(self.data)
