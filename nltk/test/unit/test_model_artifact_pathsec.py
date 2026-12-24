"""Exploit matrix for the model-artifact read/write APIs (GHSA-8mgp-746c-j5xp).

The advisory names six entry points that treated a caller-supplied model path as
an ordinary filename: ``TransitionParser.train``/``parse``,
``AveragedPerceptron.save``/``load``, ``PerceptronTagger.save_to_json`` and
``save_maxent_params``. This file drives all of them, plus the sibling
save/load helpers in the same family (punkt, the NE chunker, the CRF / Hunpos /
Stanford tagger model paths), with a path outside every allowed data root.

Three kinds of case are kept side by side on purpose:

* **escapes** -- must be refused, and must leave nothing behind outside the root.
* **over-block controls** -- the legitimate in-sandbox flows must keep working,
  so a fix cannot be "refuse everything".
* **negative controls** -- the guard is removed in-process (the advisory's bare
  ``open`` put back, or enforcement switched off) and the exploit must become
  reachable again, so none of these tests can pass by never reaching a sink.

Staging note: an "outside" target is created under ``$HOME`` (the ``sandbox`` /
``pathsec_sandbox`` fixtures in conftest.py), never in ``tempfile.mkdtemp()`` --
a private per-user system temp dir IS an allowed root on macOS/Windows, so a
target staged there would be correctly permitted and prove nothing.
"""

import builtins
import json
import os
import pathlib

import pytest

import nltk.data
import nltk.pathsec as pathsec
import nltk.tag.perceptron as perceptron
from nltk.tag.perceptron import AveragedPerceptron, PerceptronTagger

CANARY = "MODEL-ARTIFACT-CANARY"
LANG = "probeartifact"

POSIX_ONLY = pytest.mark.skipif(os.name != "posix", reason="POSIX-only path form")

_GOLD_CONLL = """
Economic  JJ     2      ATT
news  NN     3       SBJ
has       VBD       0       ROOT
little      JJ      5       ATT
effect   NN     3       OBJ
on     IN      5       ATT
financial       JJ       8       ATT
markets    NNS      6       PC
.    .      3       PU
"""


def _weights():
    return {CANARY: {"NN": 1.0}}


def _tagger():
    tagger = PerceptronTagger(load=False)
    tagger.model.weights = _weights()
    tagger.tagdict = {}
    tagger.classes = {"NN"}
    return tagger


def _plant_model_dir(loc, lang=LANG):
    """Stage the three json files ``load_from_json`` reads, as an attacker would.

    Written with the stdlib writer deliberately: this is the attacker's plant,
    staged outside the sandbox before the attack runs, not NLTK doing the I/O.
    """
    os.makedirs(loc, mode=0o700, exist_ok=True)
    for attr, value in (
        ("weights", _weights()),
        ("tagdict", {}),
        ("classes", ["NN"]),
    ):
        target = os.path.join(loc, f"averaged_perceptron_tagger_{lang}.{attr}.json")
        pathlib.Path(target).write_text(json.dumps(value), encoding="utf-8")


def _refused(call, *args, **kwargs):
    """Run *call*; return the security exception it raised, or fail loudly."""
    with pytest.raises((PermissionError, ValueError)) as excinfo:
        call(*args, **kwargs)
    return excinfo.value


def _gold_sent():
    from nltk.parse import DependencyGraph

    return DependencyGraph(_GOLD_CONLL)


def _enforce_off(monkeypatch):
    """The negative-control switch: with pathsec enforcement off every guard
    only warns, which is what the unpatched bare ``open`` amounted to."""
    monkeypatch.setattr(pathsec, "ENFORCE", False)
    monkeypatch.setattr(pathsec, "_ALLOWED_ROOTS_CACHE", None, raising=False)
    monkeypatch.setattr(pathsec, "_LAST_DATA_PATHS", None, raising=False)


# ==========================================================================
# AveragedPerceptron.save / load -- the advisory's bare-open pair
# ==========================================================================


class TestAveragedPerceptronEscapes:
    def test_load_outside_root_is_refused(self, sandbox):
        target = sandbox / "weights.json"
        target.write_text(json.dumps(_weights()), encoding="utf-8")
        model = AveragedPerceptron()
        _refused(model.load, str(target))
        assert model.weights == {}, "outside-root weights reached the caller"

    def test_save_outside_root_is_refused_and_writes_nothing(self, sandbox):
        target = sandbox / "written.json"
        _refused(AveragedPerceptron(_weights()).save, str(target))
        assert not target.exists(), "refused write still created the file"

    def test_traversal_out_of_the_root_is_refused(self, pathsec_sandbox):
        target = pathsec_sandbox.outside / "trav.json"
        target.write_text(json.dumps(_weights()), encoding="utf-8")
        rel = os.path.relpath(str(target), str(pathsec_sandbox.root))
        hop = os.path.join(str(pathsec_sandbox.root), rel)
        assert os.pardir in hop
        model = AveragedPerceptron()
        _refused(model.load, hop)
        assert model.weights == {}

    def test_bytes_and_pathlike_forms_are_validated_too(self, sandbox):
        _refused(AveragedPerceptron(_weights()).save, str(sandbox / "b.json").encode())
        _refused(AveragedPerceptron(_weights()).save, pathlib.Path(sandbox / "p.json"))
        assert not list(sandbox.iterdir())

    def test_url_scheme_traversal_is_refused(self, restricted_sandbox):
        """``http://..`` is the directory ``http:`` then ``..`` to the kernel;
        the scheme prefix must never authorize it."""
        _refused(AveragedPerceptron(_weights()).save, "http://../../escape.json")

    @POSIX_ONLY
    def test_save_through_in_root_symlink_is_refused(self, pathsec_sandbox):
        victim = pathsec_sandbox.outside / "victim.json"
        victim.write_text("untouched", encoding="utf-8")
        link = pathsec_sandbox.root / "link.json"
        os.symlink(str(victim), str(link))
        _refused(AveragedPerceptron(_weights()).save, str(link))
        assert victim.read_text(encoding="utf-8") == "untouched"

    @POSIX_ONLY
    def test_save_through_in_root_hardlink_does_not_truncate(self, pathsec_sandbox):
        victim = pathsec_sandbox.outside / "victim.json"
        victim.write_text("untouched", encoding="utf-8")
        link = pathsec_sandbox.root / "hard.json"
        try:
            os.link(str(victim), str(link))
        except OSError:
            pytest.skip("hardlink not possible here")
        _refused(AveragedPerceptron(_weights()).save, str(link))
        assert victim.read_text(encoding="utf-8") == "untouched"

    @POSIX_ONLY
    def test_load_through_in_root_hardlink_is_refused(self, pathsec_sandbox):
        secret = pathsec_sandbox.outside / "secret.json"
        secret.write_text(json.dumps(_weights()), encoding="utf-8")
        link = pathsec_sandbox.root / "hard.json"
        try:
            os.link(str(secret), str(link))
        except OSError:
            pytest.skip("hardlink not possible here")
        model = AveragedPerceptron()
        _refused(model.load, str(link))
        assert model.weights == {}


class TestAveragedPerceptronRoundTrip:
    """Over-block control: the legitimate in-sandbox flow must keep working."""

    def test_save_load_round_trip_inside_a_data_root(self, restricted_sandbox):
        target = os.path.join(restricted_sandbox, "weights.json")
        AveragedPerceptron(_weights()).save(target)
        assert os.path.exists(target)
        reloaded = AveragedPerceptron()
        reloaded.load(target)
        assert reloaded.weights == _weights()


# ==========================================================================
# PerceptronTagger.save_to_json / load_from_json / train / __init__
# ==========================================================================


class TestPerceptronTaggerEscapes:
    def test_save_to_json_outside_root_is_refused(self, sandbox):
        loc = str(sandbox / "tagger_out")
        _refused(_tagger().save_to_json, LANG, loc)
        assert not os.path.exists(loc), "refused save still created the directory"

    def test_train_save_loc_outside_root_is_refused(self, sandbox):
        loc = str(sandbox / "trained")
        tagger = PerceptronTagger(load=False)
        _refused(tagger.train, [[("a", "DT")]], loc, 1)
        assert not os.path.exists(loc)

    def test_forced_save_dir_outside_root_is_refused(self, sandbox):
        tagger = _tagger()
        tagger._save_dir = str(sandbox / "forced")
        _refused(tagger.save_to_json, LANG)
        assert not list(sandbox.iterdir())

    def test_save_to_json_traversal_out_of_the_root_is_refused(self, pathsec_sandbox):
        rel = os.path.relpath(
            str(pathsec_sandbox.outside / "trav"), str(pathsec_sandbox.root)
        )
        hop = os.path.join(str(pathsec_sandbox.root), rel)
        _refused(_tagger().save_to_json, LANG, hop)
        assert not list(pathsec_sandbox.outside.iterdir())

    @pytest.mark.parametrize("lang", ["../x", "a/b", "..", "a\x00b"])
    def test_path_shaped_lang_is_refused(self, lang, restricted_sandbox):
        loc = os.path.join(restricted_sandbox, "lang_probe")
        _refused(_tagger().save_to_json, lang, loc)
        assert not os.path.exists(loc)

    def test_load_from_json_outside_root_is_refused(self, sandbox):
        loc = str(sandbox / "tagger_in")
        _plant_model_dir(loc)
        tagger = PerceptronTagger(load=False)
        _refused(tagger.load_from_json, LANG, loc)
        assert tagger.model.weights == {}

    @pytest.mark.parametrize("wrap", [str, pathlib.Path, "pointer"])
    def test_every_loc_type_reaches_a_guard(self, wrap, sandbox):
        """str, pathlib.Path and PathPointer are three separate branches in
        load_from_json; a guard on one is not a guard on the siblings."""
        loc = str(sandbox / f"tagger_{getattr(wrap, '__name__', wrap)}")
        _plant_model_dir(loc)
        value = nltk.data.FileSystemPathPointer(loc) if wrap == "pointer" else wrap(loc)
        tagger = PerceptronTagger(load=False)
        _refused(tagger.load_from_json, LANG, value)
        assert tagger.model.weights == {}

    def test_constructor_loc_reaches_the_same_guard(self, sandbox):
        loc = str(sandbox / "tagger_ctor")
        _plant_model_dir(loc)
        _refused(PerceptronTagger, True, LANG, loc)

    def test_load_from_json_does_not_widen_the_sandbox(self, sandbox):
        """A caller-supplied dir must never be appended to nltk.data.path.

        That primitive turns containment off for the path and everything under
        it, process-wide, for every later read.
        """
        loc = str(sandbox / "tagger_widen")
        _plant_model_dir(loc)
        before = list(nltk.data.path)
        with pytest.raises(Exception):
            PerceptronTagger(load=False).load_from_json(LANG, loc)
        assert list(nltk.data.path) == before
        assert not hasattr(perceptron, "_authorize_private_dir")


class TestPerceptronTaggerRoundTrip:
    """Over-block controls for the whole train/save/load path."""

    def test_default_save_dir_is_inside_a_data_root(self, restricted_sandbox):
        tagger = PerceptronTagger(load=False)
        resolved = pathlib.Path(tagger.save_dir).resolve()
        assert resolved.is_relative_to(pathlib.Path(restricted_sandbox).resolve())
        pathsec.validate_path(tagger.save_dir, context="test")
        if os.name == "posix":
            assert (os.stat(tagger.save_dir).st_mode & 0o077) == 0
        assert tagger.save_dir == tagger.save_dir

    def test_save_then_load_round_trip(self, restricted_sandbox):
        tagger = _tagger()
        loc = tagger.save_dir
        tagger.save_to_json(lang=LANG, loc=loc)
        reloaded = PerceptronTagger(load=False)
        reloaded.load_from_json(lang=LANG, loc=loc)
        assert reloaded.model.weights == _weights()
        assert reloaded.classes == {"NN"}

    def test_train_with_default_save_loc_round_trips(self, restricted_sandbox):
        tagger = PerceptronTagger(load=False)
        sentences = [[("the", "DT"), ("dog", "NN")], [("a", "DT"), ("cat", "NN")]]
        tagger.train(sentences, save_loc=tagger.save_dir, nr_iter=2)
        reloaded = PerceptronTagger(load=False)
        reloaded.load_from_json(
            lang=tagger.lang, loc=nltk.data.FileSystemPathPointer(tagger.save_dir)
        )
        assert reloaded.model.weights == tagger.model.weights
        assert reloaded.classes == tagger.classes == {"DT", "NN"}


# ==========================================================================
# The rest of the model-artifact family reached from the same threat
# ==========================================================================


class TestSiblingModelArtifactApis:
    def test_transition_parser_parse_outside_root_is_refused(
        self, sandbox, monkeypatch
    ):
        from nltk.parse import transitionparser
        from nltk.parse.transitionparser import TransitionParser

        target = sandbox / "model.pickle"
        target.write_bytes(b"\x80\x04N.")
        opened = []
        real_open = transitionparser.pathsec_open

        def recording_open(path, *args, **kwargs):
            opened.append(str(path))
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(transitionparser, "pathsec_open", recording_open)
        with pytest.raises(PermissionError):
            TransitionParser("arc-standard").parse([_gold_sent()], str(target))
        assert opened == [str(target)], "parse() did not route the read via pathsec"

    def test_transition_parser_train_outside_root_is_refused(self, sandbox):
        pytest.importorskip("sklearn")
        from nltk.parse.transitionparser import TransitionParser

        target = str(sandbox / "trained.pickle")
        with pytest.raises(PermissionError):
            TransitionParser("arc-standard").train([_gold_sent()], target, False)
        assert not os.path.exists(target)

    def test_transition_parser_round_trip_inside_a_data_root(self, restricted_sandbox):
        pytest.importorskip("sklearn")
        from nltk.parse.transitionparser import TransitionParser

        target = os.path.join(restricted_sandbox, "tp.model")
        parser = TransitionParser("arc-standard")
        parser.train([_gold_sent()], target, verbose=False)
        assert os.path.exists(target)
        assert len(parser.parse([_gold_sent()], target)) == 1

    def test_save_maxent_params_outside_root_is_refused(self, sandbox):
        numpy = pytest.importorskip("numpy")
        from nltk.classify.maxent import save_maxent_params

        loc = str(sandbox / "maxent_out")
        _refused(
            save_maxent_params,
            numpy.array([1.0]),
            {("a", "b", "L"): 0},
            ["L"],
            {},
            loc,
        )
        assert not os.path.exists(loc)

    def test_save_punkt_params_outside_root_is_refused(self, sandbox):
        from nltk.tokenize.punkt import PunktParameters, save_punkt_params

        loc = str(sandbox / "punkt_out")
        _refused(save_punkt_params, PunktParameters(), loc)
        assert not os.path.exists(loc)

    def test_save_punkt_params_default_is_inside_a_data_root(self, restricted_sandbox):
        from nltk.tokenize.punkt import PunktParameters, save_punkt_params

        out = save_punkt_params(PunktParameters())
        assert pathlib.Path(out).resolve().is_relative_to(
            pathlib.Path(restricted_sandbox).resolve()
        )
        assert os.path.exists(os.path.join(out, "collocations.tab"))

    def test_ne_chunker_save_params_outside_root_is_refused(self, sandbox):
        from nltk.chunk.named_entity import Maxent_NE_Chunker

        chunker = object.__new__(Maxent_NE_Chunker)
        chunker._fmt = "multiclass"
        chunker._save_dir = None
        loc = str(sandbox / "ne_out")
        _refused(chunker.save_params, loc)
        assert not os.path.exists(loc)

    def test_crf_set_model_file_outside_root_is_refused(self, sandbox):
        from nltk.tag.crf import CRFTagger

        target = sandbox / "model.crf.tagger"
        target.write_bytes(b"stub")
        _refused(object.__new__(CRFTagger).set_model_file, str(target))

    def test_crf_train_outside_root_is_refused(self, sandbox):
        pytest.importorskip("pycrfsuite")
        from nltk.tag.crf import CRFTagger

        target = sandbox / "trained.crf.tagger"
        _refused(CRFTagger().train, [[("dog", "N"), ("runs", "V")]], str(target))
        assert not target.exists()

    def test_hunpos_outside_model_is_refused_before_spawn(self, sandbox, monkeypatch):
        import nltk.tag.hunpos as hunpos

        model = sandbox / "en_wsj.model"
        model.write_text("stub", encoding="utf-8")
        spawned = []
        monkeypatch.setattr(hunpos, "find_binary", lambda *a, **k: "hunpos-tag")
        monkeypatch.setattr(hunpos, "find_file", lambda p, **k: p)
        monkeypatch.setattr(hunpos, "Popen", lambda cmd, **k: spawned.append(cmd))
        _refused(hunpos.HunposTagger, str(model))
        assert spawned == []

    def test_stanford_outside_model_is_refused_before_the_jvm(
        self, sandbox, monkeypatch
    ):
        import nltk.tag.stanford as stanford

        target = sandbox / "english.tagger"
        target.write_text("stub", encoding="utf-8")
        launched = []
        monkeypatch.setattr(stanford, "java", lambda cmd, **k: launched.append(cmd))
        tagger = object.__new__(stanford.StanfordPOSTagger)
        tagger._stanford_model = str(target)
        tagger._stanford_jar = "unused.jar"
        tagger._encoding = "utf8"
        tagger.java_options = "-mx1000m"
        _refused(tagger.tag_sents, [["What", "is"]])
        assert launched == []


# ==========================================================================
# Negative controls: with the guard gone the advisory's exploit returns
# ==========================================================================


class TestNegativeControls:
    def test_bare_open_reopens_the_advisory_write(self, sandbox, monkeypatch):
        """Put the advisory's own bug back and the escape must return."""
        target = sandbox / "bare.json"

        def bare_save(self, path):
            with open(path, "w") as fout:
                return json.dump(self.weights, fout)

        monkeypatch.setattr(AveragedPerceptron, "save", bare_save)
        AveragedPerceptron(_weights()).save(str(target))
        assert CANARY in target.read_text(encoding="utf-8")

    def test_enforce_off_lets_the_read_escape(self, sandbox, monkeypatch):
        target = sandbox / "weights.json"
        target.write_text(json.dumps(_weights()), encoding="utf-8")
        _enforce_off(monkeypatch)
        model = AveragedPerceptron()
        with pytest.warns(RuntimeWarning):
            model.load(str(target))
        assert model.weights == _weights(), "guard disabled but read still blocked"

    def test_enforce_off_lets_the_save_to_json_write_escape(
        self, sandbox, monkeypatch
    ):
        loc = str(sandbox / "unguarded")
        _enforce_off(monkeypatch)
        with pytest.warns(RuntimeWarning):
            _tagger().save_to_json(lang=LANG, loc=loc)
        assert sorted(os.listdir(loc)), "no files written with the guard removed"

    def test_enforce_off_lets_the_maxent_write_escape(self, sandbox, monkeypatch):
        numpy = pytest.importorskip("numpy")
        from nltk.classify.maxent import save_maxent_params

        loc = str(sandbox / "maxent_unguarded")
        _enforce_off(monkeypatch)
        with pytest.warns(RuntimeWarning):
            save_maxent_params(numpy.array([1.0]), {}, ["L"], {}, loc)
        assert os.path.exists(os.path.join(loc, "labels.txt"))

    def test_bare_open_reopens_the_transition_parser_write(self, sandbox, monkeypatch):
        pytest.importorskip("sklearn")
        from nltk.parse import transitionparser

        target = str(sandbox / "unguarded.pickle")
        monkeypatch.setattr(
            transitionparser,
            "pathsec_open",
            lambda path, mode="r", **kwargs: builtins.open(path, mode),
        )
        transitionparser.TransitionParser("arc-standard").train(
            [_gold_sent()], target, False
        )
        assert os.path.getsize(target) > 0

    def test_widening_nltk_data_path_reopens_the_read(self, sandbox, monkeypatch):
        """The removed ``_authorize_private_dir`` primitive, reconstructed."""
        loc = str(sandbox / "widened")
        _plant_model_dir(loc)
        monkeypatch.setattr(nltk.data, "path", list(nltk.data.path) + [loc])
        monkeypatch.setattr(pathsec, "_ALLOWED_ROOTS_CACHE", None, raising=False)
        monkeypatch.setattr(pathsec, "_LAST_DATA_PATHS", None, raising=False)
        tagger = PerceptronTagger(load=False)
        tagger.load_from_json(LANG, loc)
        assert tagger.model.weights == _weights()
