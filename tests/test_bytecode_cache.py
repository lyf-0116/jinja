import os

import pytest

from jinja2 import BytecodeCache
from jinja2 import DictLoader
from jinja2 import Environment
from jinja2 import FunctionLoader
from jinja2.bccache import Bucket
from jinja2.bccache import FileSystemBytecodeCache
from jinja2.bccache import MemcachedBytecodeCache
from jinja2.exceptions import TemplateNotFound
from jinja2.nativetypes import NativeEnvironment
from jinja2.sandbox import SandboxedEnvironment


@pytest.fixture
def env(package_loader, tmp_path):
    bytecode_cache = FileSystemBytecodeCache(str(tmp_path))
    return Environment(loader=package_loader, bytecode_cache=bytecode_cache)


class TestByteCodeCache:
    def test_simple(self, env):
        tmpl = env.get_template("test.html")
        assert tmpl.render().strip() == "BAR"
        pytest.raises(TemplateNotFound, env.get_template, "missing.html")


class TestSharedCache:
    """Environments with different code generation options must not load
    each other's bytecode from a shared cache.
    """

    @pytest.fixture(params=[False, True], ids=["normal-first", "sandbox-first"])
    def sandbox_order(self, request):
        return request.param

    def test_sandboxed_and_normal(self, tmp_path, sandbox_order):
        cache = FileSystemBytecodeCache(str(tmp_path))
        source = "{{ f(2) }}"
        envs = [
            Environment(loader=DictLoader({"index": source}), bytecode_cache=cache),
            SandboxedEnvironment(
                loader=DictLoader({"index": source}), bytecode_cache=cache
            ),
        ]

        for env in envs:
            env.globals["f"] = lambda x: x + 1

        if sandbox_order:
            envs.reverse()

        for env in envs:
            assert env.get_template("index").render() == "3"

        # Each environment gets its own cache entry.
        assert len(os.listdir(tmp_path)) == 2

    @pytest.fixture(params=[False, True], ids=["normal-first", "native-first"])
    def native_order(self, request):
        return request.param

    def test_native_and_normal(self, tmp_path, native_order):
        cache = FileSystemBytecodeCache(str(tmp_path))
        source = "{{ 1 + 1 }}"
        envs = [
            Environment(loader=DictLoader({"index": source}), bytecode_cache=cache),
            NativeEnvironment(
                loader=DictLoader({"index": source}), bytecode_cache=cache
            ),
        ]

        if native_order:
            envs.reverse()

        results = {type(env): env.get_template("index").render() for env in envs}
        assert results[Environment] == "2"
        assert results[NativeEnvironment] == 2
        assert len(os.listdir(tmp_path)) == 2

    def test_loader_identity_without_filename(self, tmp_path):
        # Loaders that don't provide a filename are distinguished by type.
        cache = FileSystemBytecodeCache(str(tmp_path))
        dict_env = Environment(loader=DictLoader({"index": "a"}), bytecode_cache=cache)
        func_env = Environment(
            loader=FunctionLoader(lambda name: "a"), bytecode_cache=cache
        )

        assert dict_env.get_template("index").render() == "a"
        assert func_env.get_template("index").render() == "a"
        assert len(os.listdir(tmp_path)) == 2


class TestCacheKey:
    @pytest.fixture
    def bcc(self):
        return BytecodeCache()

    def test_deterministic(self, bcc):
        env = Environment()
        key1 = bcc.get_cache_key("index", environment=env, loader=DictLoader({}))
        key2 = bcc.get_cache_key("index", environment=env, loader=DictLoader({}))
        assert key1 == key2

    def test_legacy_call_still_works(self, bcc):
        assert bcc.get_cache_key("index", "filename.html") == bcc.get_cache_key(
            "index", "filename.html"
        )

    @pytest.mark.parametrize(
        "env_factory",
        [
            lambda: Environment(),
            lambda: SandboxedEnvironment(),
            lambda: Environment(enable_async=True),
            lambda: Environment(autoescape=True),
            lambda: NativeEnvironment(),
            lambda: Environment(finalize=lambda x: x),
        ],
    )
    def test_environment_options_change_key(self, bcc, env_factory):
        env = env_factory()
        other = env_factory()
        assert bcc.get_cache_key("index", environment=env) == bcc.get_cache_key(
            "index", environment=other
        )

    @pytest.mark.parametrize(
        "other",
        [
            SandboxedEnvironment(),
            Environment(enable_async=True),
            Environment(autoescape=True),
            NativeEnvironment(),
            Environment(finalize=lambda x: x),
        ],
    )
    def test_environment_options_differ(self, bcc, other):
        env = Environment()
        assert bcc.get_cache_key("index", environment=env) != bcc.get_cache_key(
            "index", environment=other
        )

    def test_loader_type_changes_key(self, bcc):
        env = Environment()
        dict_key = bcc.get_cache_key("index", environment=env, loader=DictLoader({}))
        func_key = bcc.get_cache_key(
            "index", environment=env, loader=FunctionLoader(lambda name: "a")
        )
        no_loader_key = bcc.get_cache_key("index", environment=env)
        assert dict_key != func_key
        assert dict_key != no_loader_key

    def test_filename_takes_precedence_over_loader(self, bcc):
        env = Environment()
        key1 = bcc.get_cache_key(
            "index", "filename.html", environment=env, loader=DictLoader({})
        )
        key2 = bcc.get_cache_key(
            "index",
            "filename.html",
            environment=env,
            loader=FunctionLoader(lambda n: "a"),
        )
        assert key1 == key2


class MockMemcached:
    class Error(Exception):
        pass

    key = None
    value = None
    timeout = None

    def get(self, key):
        return self.value

    def set(self, key, value, timeout=None):
        self.key = key
        self.value = value
        self.timeout = timeout

    def get_side_effect(self, key):
        raise self.Error()

    def set_side_effect(self, *args):
        raise self.Error()


class TestMemcachedBytecodeCache:
    def test_dump_load(self):
        memcached = MockMemcached()
        m = MemcachedBytecodeCache(memcached)

        b = Bucket(None, "key", "")
        b.code = "code"
        m.dump_bytecode(b)
        assert memcached.key == "jinja2/bytecode/key"

        b = Bucket(None, "key", "")
        m.load_bytecode(b)
        assert b.code == "code"

    def test_exception(self):
        memcached = MockMemcached()
        memcached.get = memcached.get_side_effect
        memcached.set = memcached.set_side_effect
        m = MemcachedBytecodeCache(memcached)
        b = Bucket(None, "key", "")
        b.code = "code"

        m.dump_bytecode(b)
        m.load_bytecode(b)

        m.ignore_memcache_errors = False

        with pytest.raises(MockMemcached.Error):
            m.dump_bytecode(b)

        with pytest.raises(MockMemcached.Error):
            m.load_bytecode(b)
