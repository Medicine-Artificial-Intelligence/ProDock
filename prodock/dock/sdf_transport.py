"""Explicit, narrow GNINA SDF resonance compatibility transport.

The input file is never modified. This recognizes charge-separated sulfoxides,
not arbitrary charged sulfur compounds. It changes only an equivalent resonance
depiction, preserving atom indices, isotopes, net charge, stereo tags and all
coordinates. It is opt-in because native engine input bytes change.
"""
from pathlib import Path
import hashlib


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_sulfoxide_molecule(molecule):
    from rdkit import Chem
    original = Chem.Mol(molecule)
    mol = Chem.RWMol(original)
    changes = []
    for sulfur in mol.GetAtoms():
        if (sulfur.GetAtomicNum() != 16 or sulfur.GetFormalCharge() != 1
                or sulfur.GetDegree() != 3 or sulfur.GetNumRadicalElectrons()
                or sulfur.GetTotalNumHs(includeNeighbors=True)):
            continue
        neighbors = list(sulfur.GetNeighbors())
        oxygen = [a for a in neighbors if a.GetAtomicNum() == 8
                  and a.GetFormalCharge() == -1 and a.GetDegree() == 1
                  and not a.GetNumRadicalElectrons()
                  and not a.GetTotalNumHs(includeNeighbors=True)]
        carbons = [a for a in neighbors if a.GetAtomicNum() == 6]
        if len(oxygen) != 1 or len(carbons) != 2:
            continue
        oxygen = oxygen[0]
        bonds = [mol.GetBondBetweenAtoms(sulfur.GetIdx(), a.GetIdx()) for a in neighbors]
        if any(b.GetBondType() != Chem.BondType.SINGLE for b in bonds):
            continue
        bond = mol.GetBondBetweenAtoms(sulfur.GetIdx(), oxygen.GetIdx())
        sulfur.SetFormalCharge(0)
        oxygen.SetFormalCharge(0)
        bond.SetBondType(Chem.BondType.DOUBLE)
        changes.append({'sulfur_atom_index': sulfur.GetIdx(), 'oxygen_atom_index': oxygen.GetIdx(),
                        'rule': 'charge_separated_sulfoxide_to_neutral_double_bond'})
    if not changes:
        return original, []
    result = mol.GetMol()
    Chem.SanitizeMol(result)
    if Chem.GetFormalCharge(result) != Chem.GetFormalCharge(original):
        raise ValueError('Sulfoxide transport changed net charge')
    for old, new in zip(original.GetAtoms(), result.GetAtoms()):
        if ((old.GetAtomicNum(), old.GetIsotope(), old.GetChiralTag(), old.GetAtomMapNum()) !=
                (new.GetAtomicNum(), new.GetIsotope(), new.GetChiralTag(), new.GetAtomMapNum())):
            raise ValueError('Sulfoxide transport changed atom identity or stereo')
        if old.GetTotalNumHs(includeNeighbors=True) != new.GetTotalNumHs(includeNeighbors=True):
            raise ValueError('Sulfoxide transport changed attached hydrogens')
    for old, new in zip(original.GetConformers(), result.GetConformers()):
        if not (old.GetPositions() == new.GetPositions()).all():
            raise ValueError('Sulfoxide transport moved atoms')
    return result, changes


def prepare_sdf_transport(source, destination):
    """Return provenance; write a fresh transport SDF only if a rule applies."""
    from rdkit import Chem
    source, destination = Path(source), Path(destination)
    if source.suffix.lower() != '.sdf':
        raise ValueError('Sulfoxide resonance normalization requires an SDF input')
    before = _hash(source)
    molecules, records = [], []
    for index, molecule in enumerate(Chem.SDMolSupplier(str(source), removeHs=False)):
        if molecule is None:
            raise ValueError('Invalid original SDF; transport does not repair unparseable inputs')
        normalized, changes = normalize_sulfoxide_molecule(molecule)
        molecules.append(normalized)
        records.append({'record_index': index, 'changes': changes})
    if not molecules:
        raise ValueError('Empty original SDF')
    changed = any(row['changes'] for row in records)
    if _hash(source) != before:
        raise ValueError('Original SDF changed while preparing transport')
    report = {'policy': 'sulfoxide_resonance_v1', 'original_path': str(source.resolve()),
              'original_sha256': before, 'changed': changed, 'records': records,
              'coordinates_changed': False, 'net_charge_changed': False,
              'isotopes_changed': False, 'stereo_tags_changed': False}
    if changed:
        with destination.open('x') as handle:
            with Chem.SDWriter(handle) as writer:
                for molecule in molecules:
                    writer.write(molecule)
        # Verify the actual serialized transport, not just the in-memory edit.
        loaded = list(Chem.SDMolSupplier(str(destination), removeHs=False))
        if len(loaded) != len(molecules) or any(m is None for m in loaded):
            raise ValueError('Transport SDF did not round-trip')
        maximum_error = 0.0
        for expected, actual in zip(molecules, loaded):
            if Chem.MolToSmiles(expected) != Chem.MolToSmiles(actual):
                raise ValueError('Transport SDF round-trip changed chemical state')
            error = float(abs(expected.GetConformer().GetPositions() - actual.GetConformer().GetPositions()).max())
            maximum_error = max(maximum_error, error)
            if error > 1e-10:
                raise ValueError('Transport SDF round-trip changed coordinates')
        report['max_serialized_coordinate_difference_A'] = maximum_error
        report['transport_sha256'] = _hash(destination)
    return report
