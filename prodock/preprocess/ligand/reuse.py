"""Reuse complete audited preparation artifacts, including graph/atom mappings."""

from pathlib import Path
import json
import tempfile

from prodock.reuse import ArtifactCache, atomic_copy, content_key, source_identity, versions


def prepare_cached(smiles, output_dir, *, cache_dir, publication_policy="auto", **options):
    from .audited import prepare_audited_ligand

    destination = Path(output_dir)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    recipe = {
        "stage": "audited-ligand-v1",
        "smiles": smiles,
        "options": options,
        "versions": versions("rdkit", "meeko", "numpy"),
        "source": source_identity(Path(__file__).parent),
    }
    key = content_key(recipe)
    cache = ArtifactCache(Path(cache_dir) / "preparation")
    with cache.lock(key):
        entry = cache.get(key)
        hit = entry is not None
        if entry is None:
            with tempfile.TemporaryDirectory(prefix="prodock-prepare-") as temporary:
                result = prepare_audited_ligand(smiles, Path(temporary) / "prepared", **options)
                cache.put(
                    key,
                    {"recipe": recipe, "result": result},
                    {name: Path(path) for name, path in result["paths"].items()},
                )
            entry = cache.get(key)
        if entry is None:
            raise RuntimeError("Cannot verify prepared ligand cache entry")
        payload, files = entry
        # Return only a verified completed artifact set; metadata states visibility.
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".preparation-", dir=destination.parent) as temporary:
            staged = Path(temporary) / "complete"
            staged.mkdir()
            for name, path in files.items():
                atomic_copy(path, staged / name)
            result = {
                **{k: v for k, v in payload["result"].items() if k != "publication"},
                "paths": {n: str(destination / n) for n in files},
                "reuse": {"hit": hit, "key": key, "recipe": recipe},
            }
            (staged / "preparation.json").write_text(json.dumps(result, indent=2) + "\n")
            from prodock.reuse import publish_artifact_directory

            result["publication"] = publish_artifact_directory(staged, destination, policy=publication_policy)
        return result


def prepare_cached_result(
    smiles,
    *,
    cache_dir,
    output_dir=None,
    parent_mol=None,
    fragment_info=None,
    publication_policy="auto",
    **options,
):
    """Return the internal result and JSON metadata; cache full state recipes.

    A cache miss keeps the prepared molecule in memory. Cache hits read the
    verified portable SDF artifacts; no unsafe pickle deserialization is used.
    """
    from rdkit import Chem
    from .audited import PreparedLigand, prepare_ligand_result, write_prepared_ligand

    destination = Path(output_dir) if output_dir is not None else None
    if destination is not None and (destination.exists() or destination.is_symlink()):
        raise FileExistsError(destination)
    recipe = {
        "stage": "audited-ligand-v2",
        "smiles": smiles,
        "options": options,
        "fragment_selection": fragment_info,
        "versions": versions("rdkit", "meeko", "numpy", "dimorphite-dl"),
        "source": source_identity(Path(__file__).parent),
    }
    key = content_key(recipe)
    cache = ArtifactCache(Path(cache_dir) / "preparation")
    prepared = None
    with cache.lock(key):
        entry = cache.get(key)
        hit = entry is not None
        if entry is None:
            prepared = prepare_ligand_result(smiles, parent_mol=parent_mol, fragment_info=fragment_info, **options)
            with tempfile.TemporaryDirectory(prefix="prodock-prepare-") as temporary:
                manifest = write_prepared_ligand(prepared, Path(temporary) / "complete")
                cache.put(
                    key,
                    {"recipe": recipe, "result": prepared.metadata},
                    {name: Path(path) for name, path in manifest["paths"].items()},
                )
            entry = cache.get(key)
        if entry is None:
            raise RuntimeError("Cannot verify prepared ligand cache entry")
        payload, files = entry
        sdf_only = options.get("output_format") == "sdf"
        required = {"generated.sdf", "graph_reference.sdf"}
        if not sdf_only:
            required |= {"ligand.pdbqt", "atom_map.json"}
        if set(files) != required or (payload["result"].get("output_format") == "sdf") != sdf_only:
            raise RuntimeError("Preparation cache entry does not match its requested format")
        if prepared is None:
            molecule = Chem.SDMolSupplier(str(files["generated.sdf"]), removeHs=False)[0]
            reference = Chem.SDMolSupplier(str(files["graph_reference.sdf"]), removeHs=False)[0]
            if molecule is None or reference is None:
                raise RuntimeError("Cannot read verified preparation graph")
            pdbqt = None if sdf_only else files["ligand.pdbqt"].read_text()
            atom_map = None if sdf_only else json.loads(files["atom_map.json"].read_text())
            prepared = PreparedLigand(molecule, reference, pdbqt, atom_map, payload["result"])
        prepared.metadata = {**prepared.metadata, "reuse": {"hit": hit, "key": key, "recipe": recipe}}
        manifest = (
            write_prepared_ligand(
                prepared,
                destination,
                publication_policy=publication_policy,
                retained_sdf=files if sdf_only and hit else None,
            )
            if destination is not None
            else {**prepared.metadata, "artifacts_retained": False}
        )
    return prepared, manifest
