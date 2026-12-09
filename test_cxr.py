"""Checks for the X-ray-personalised twin (python -m unittest test_cxr).
Model-free except TestRealImage, which runs only with CXR_SAMPLE=<path to a chest X-ray>."""
import math
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from airway_tree import AirwayTree
from components import AnesthesiaMachinePlant, I_V, I_VR
from digital_twin import Demographics, DigitalTwin, VirtualLeonLink
from leon_control import AnesthesiaControlSystem, PlantActuatorInterface, PlantSensorInterface
from lung import LungMechanics
from patient_lung import (LungImage, PatientLungModel, RegionalMechanics, ZONES, envelope_depth,
                          predicted_tlc_l)
from utils import cc


def synthetic_image(inv=None, mm=0.7, H=512):
    yy, xx = np.mgrid[:H, :H]
    ell = lambda cx, cy, a, b: ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 <= 1
    zones = {z: 0.0 for z in ZONES}
    zones.update(inv or {})
    return LungImage(ell(170, 260, 75, 160), ell(342, 270, 70, 150),
                     (abs(xx - 256) <= 12) & (yy >= 60) & (yy <= 140), mm, zones)


def run_plant(mech, T, mode='VCV', every=None, tone0=None):
    p = AnesthesiaMachinePlant()
    if tone0 is None:
        p.patient.mechanics = mech
    else:
        p.patient.set_tree_mechanics(mech, tone0)
    p._state = p._initial_state()
    p._inv0 = p._invariant(p._state)
    c = AnesthesiaControlSystem(PlantSensorInterface(p), PlantActuatorInterface(p))
    c.settings.mode = mode
    out = []
    for k in range(int(T / 0.0025)):
        c.step(0.0025)
        p.step(0.0025)
        if every:
            every(p, k)
        else:
            s = p.get_states()
            out.append((s['Paw_cmh2o'], s['flow_lpm'], s['lung_vol_ml']))
    return np.array(out), p


class TestEnvelope(unittest.TestCase):
    def test_ellipsoid_volume(self):
        a, b, c = 60.0, 72.0, 100.0                   # semi-axes x, depth, z (px)
        yy, xx = np.mgrid[:256, :256]
        mask = ((xx - 128) / a) ** 2 + ((yy - 128) / c) ** 2 <= 1
        V = envelope_depth(mask, ratio=b / a).sum()
        self.assertAlmostEqual(V / (4 / 3 * math.pi * a * b * c), 1.0, delta=0.03)


class TestPatientLung(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = PatientLungModel(synthetic_image({'R_lower': 1.0}), 175, 'M', 40)

    def test_tree_fills_envelope(self):
        m = self.m
        terms = np.flatnonzero(m.terminal_point >= 0)
        self.assertEqual(len(terms), len(m.points))                 # one terminal per seed point
        self.assertTrue(all(m.inside(m.end[b]) for b in terms))
        self.assertEqual(m.K, 8)
        self.assertAlmostEqual(m.region_fraction.sum(), 1.0, places=9)

    def test_trachea_from_mask(self):
        self.assertAlmostEqual(self.m.trachea_d_m, 25 * self.m.s, places=9)

    def test_volumes(self):
        m = self.m
        w_img, w_pred = 1 / 0.6 ** 2, 1 / 0.7 ** 2               # DICOM-scaled: inverse-variance blend
        self.assertAlmostEqual(m.tlc_l, (w_img * m.tlc_img_l + w_pred * m.tlc_pred_l) / (w_img + w_pred))
        png = PatientLungModel(synthetic_image(mm=None), 175, 'M', 40, n_seed=300)
        self.assertAlmostEqual(png.tlc_l, predicted_tlc_l(175, 'M'))   # no scale → equations only
        self.assertLess(m.frc_l, 0.75 * 0.80 * m.tlc_l)               # supine + anaesthesia

    def test_involvement_maps_to_right_lower_regions(self):
        m = self.m
        right_lower = m.region_zones[:, ZONES.index('R_lower')]
        np.testing.assert_allclose(m.region_involvement, right_lower)  # involvement 1.0 only there
        self.assertTrue(np.all(m.region_involvement[m.region_zones[:, 3:].sum(axis=1) > 0.99] == 0))

    def test_regions_widen_with_their_volume(self):
        m = self.m
        self.assertTrue(np.all((m.region_R_exponent > 0.5) & (m.region_R_exponent < 3.6)), m.region_R_exponent)
        mech = RegionalMechanics(m, 50.0, tone=0.1)
        R0 = mech.Rk_at(np.zeros(m.K))
        R1 = mech.Rk_at(0.3 * m.frc_k)                         # each region 30 % above its FRC
        np.testing.assert_allclose(R1 / R0, np.cbrt(1.3) ** -m.region_R_exponent)

    def test_resistance_comparable_to_weibel(self):
        png = PatientLungModel(synthetic_image(mm=None), 175, 'M', 40)
        k1t, k2t = png.trachea_K(0.1)
        R_patient = k1t + k2t * 0.5e-3 + 1 / np.sum(1 / png.region_R(0.1))
        k1, k2 = AirwayTree(175, 'M', 40).rohrer(0.1)
        R_weibel = k1 + k2 * 0.5e-3
        self.assertTrue(1 / 1.5 < R_patient / R_weibel < 1.5, R_patient / R_weibel)


def fake_model(Rk_cmh2o, frac):
    Rk = cc.cmh2o_to_pa(np.asarray(Rk_cmh2o, float)) / 1e-3
    return SimpleNamespace(K=len(frac), frc_aerated_k=np.asarray(frac, float),
                           region_R=lambda tone: Rk.copy(), trachea_K=lambda tone: (0.0, 0.0))


class TestRegionalMechanics(unittest.TestCase):
    def test_identical_regions_equal_single_compartment(self):
        lin = LungMechanics(1.0 + 8.0 / 4, 50.0)
        reg = RegionalMechanics(fake_model([8.0] * 4, [1] * 4), 50.0, tone=0.0, ett=(0, 0), tissue=(1.0, 0))
        a, _ = run_plant(lin, 6.0)
        b, p = run_plant(reg, 6.0)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * np.abs(a).max())
        self.assertAlmostEqual(p.state[I_VR].sum(), p.state[I_V], delta=1e-15)

    def test_pendelluft(self):
        """Zero mouth flow with unequal regional pressures: gas moves from one region to the other."""
        reg = RegionalMechanics(fake_model([2.0, 40.0], [1, 1]), 50.0, tone=0.0, ett=(0, 0), tissue=(1.0, 0))
        Vk = np.array([300e-6, 100e-6])
        Pel = Vk / reg.Ck
        G = np.sum(1 / reg.Rk)
        paw = np.sum(Pel / reg.Rk) / G                 # makes the right-hand side zero → Q = 0
        Q, Qk = reg.regional_flows(paw, 0.0, Vk)
        self.assertAlmostEqual(Q, 0.0, delta=1e-15)
        self.assertLess(Qk[0], 0.0)
        self.assertAlmostEqual(Qk[0], -Qk[1], delta=1e-15)


class TestRegionalTwin(unittest.TestCase):
    """Hidden regional patient (right lower lung 80 % consolidated, C 40) seen only through the link."""

    @classmethod
    def setUpClass(cls):
        demo = Demographics(175, 'M', 40, 75)
        cls.lung = PatientLungModel(synthetic_image({'R_lower': 0.8}), demo.height_cm, demo.sex, demo.age)
        mech = RegionalMechanics(cls.lung, 40.0, tone=0.1)
        twin = DigitalTwin(demo, lung=cls.lung)
        cls.ext = {'V_ee': None, 'V_ei': None}
        link = None

        def every(p, k):
            nonlocal link
            if link is None:
                link = VirtualLeonLink(p)
                p.patient.frc = cls.lung.frc_l * 1e-3
            if k % 4 == 0:
                twin.update(link.read())
            if p.t > 20.0:                              # record last breath's regional extremes
                v = p.state[I_VR][:cls.lung.K].copy()
                tot = v.sum()
                if cls.ext['V_ee'] is None or tot < cls.ext['V_ee'].sum():
                    cls.ext['V_ee'] = v
                if cls.ext['V_ei'] is None or tot > cls.ext['V_ei'].sum():
                    cls.ext['V_ei'] = v
        _, cls.plant = run_plant(mech, 26.0, every=every, tone0=0.1)
        cls.twin = twin

    def test_compliance_ventilation_and_strain(self):
        est = self.twin.est
        self.assertAlmostEqual(est['measured']['C_ml_cmh2o'], 40.0, delta=2.0)
        V_ee, V_ei = self.ext['V_ee'], self.ext['V_ei']
        dv_true = (V_ei - V_ee) * 1e6
        np.testing.assert_allclose(est['inferred']['dv_k_ml'], dv_true, rtol=0.10)
        strain_true = dv_true.sum() * 1e-6 / (self.lung.frc_aerated_k + V_ee).sum()
        self.assertAlmostEqual(est['inferred']['strain_global'], strain_true, delta=0.1 * strain_true)
        vi = est['inferred']['ventilation_index_k']           # consolidated regions get less per unit lung
        self.assertLess(vi[np.argmax(self.lung.region_involvement)], 1.0)

    def test_consolidated_regions_have_less_aerated_volume(self):
        inv = self.lung.region_involvement
        self.assertGreater(inv.max(), 0.3)
        self.assertLess(self.lung.frc_aerated_k.sum(), 0.95 * self.lung.frc_l * 1e-3)
        self.assertIn('alerts', self.twin.est)


class TestCTModel(unittest.TestCase):
    """Five box lobes inside a larger scan, anisotropic voxels: no TotalSegmentator needed."""

    @classmethod
    def setUpClass(cls):
        from ct_ingest import LOBE_CLASSES, CTCase
        from patient_ct import PatientCTLungModel
        shape = (64, 64, 48)
        boxes = [(slice(8, 30), slice(10, 50), slice(28, 44)), (slice(8, 30), slice(10, 50), slice(18, 28)),
                 (slice(8, 30), slice(10, 50), slice(4, 18)), (slice(34, 56), slice(10, 50), slice(22, 44)),
                 (slice(34, 56), slice(10, 50), slice(4, 22))]
        lobes = {}
        for k, b in zip(LOBE_CLASSES, boxes):
            m = np.zeros(shape, bool)
            m[b] = True
            lobes[k] = m
        cls.affine = np.diag([1.5, 1.5, 2.5, 1.0])
        cls.affine[:3, 3] = (-40.0, 10.0, -100.0)
        cls.case = CTCase('test', 'synthetic', 'synthetic', np.zeros(shape, np.float32), cls.affine,
                          lobes, np.zeros(shape, bool), (1.5, 1.5, 2.5))
        cls.lobe_voxels = [int(lobes[k].sum()) for k in LOBE_CLASSES]
        cls.m = PatientCTLungModel(cls.case, n_seed=800)

    def test_lobe_volumes(self):
        np.testing.assert_allclose(self.m.lobe_volume_l, np.array(self.lobe_voxels) * 1.5 * 1.5 * 2.5 / 1e6)
        self.assertAlmostEqual(self.m.lung_volume_l, self.case.lung_volume_l)

    def test_tree_and_lobes(self):
        m = self.m
        terms = np.flatnonzero(m.terminal_point >= 0)
        self.assertEqual(len(terms), 800)
        self.assertTrue(np.all(m.parent[1:] < np.arange(1, len(m.gen))))  # children after parents
        self.assertTrue(set(m.term_region) <= set(range(5)))
        self.assertEqual(len(set(m.term_region)), 5)
        # world position of each terminal's seed lies in the lobe it was assigned (crop affine is consistent)
        seeds_mm = m.points[m.terminal_point[terms]] * 1e3 + m.carina_mm
        ijk = np.rint((seeds_mm - self.affine[:3, 3]) / np.diag(self.affine)[:3]).astype(int)
        from ct_ingest import LOBE_CLASSES
        full_label = np.argmax([self.case.lobes[k][tuple(ijk.T)] for k in LOBE_CLASSES], axis=0)
        np.testing.assert_array_equal(full_label, m.term_region)

    def test_meshes_closed_and_inside(self):
        lo = (np.array([8, 10, 4]) - 1) * np.diag(self.affine)[:3] + self.affine[:3, 3]
        hi = (np.array([56, 50, 44]) + 1) * np.diag(self.affine)[:3] + self.affine[:3, 3]
        for v, f in self.m.meshes:
            self.assertGreater(len(f), 0)
            world = v * 1e3 + self.m.carina_mm
            self.assertTrue(np.all(world >= lo - 1e-3) and np.all(world <= hi + 1e-3))


class TestStorage(unittest.TestCase):
    def test_roundtrip_and_confirmation_required(self):
        from cxr_ingest import Case, load_case, save_case
        img = synthetic_image()
        c = Case('ab' * 32, 'test', 0.7, {'Consolidation': 0.1}, {z: 0.0 for z in ZONES},
                 masks={'right': img.right, 'left': img.left, 'trachea': img.trachea},
                 image512=np.zeros((512, 512)))
        with self.assertRaises(ValueError):
            c.lung_image()
        c.zones_confirmed, c.confirmed_by = {z: 0.2 for z in ZONES}, 'Dr Test'
        with tempfile.TemporaryDirectory() as d:
            back = load_case(save_case(c, d))
        self.assertEqual(back.zones_confirmed, c.zones_confirmed)
        np.testing.assert_array_equal(back.masks['right'], img.right)

    def test_dicom_scale(self):
        import pydicom
        from pydicom.dataset import FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, generate_uid
        from cxr_ingest import load_cxr
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.1.1'
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = pydicom.Dataset()
        ds.file_meta = meta
        ds.Rows = ds.Columns = 64
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
        ds.SamplesPerPixel, ds.PixelRepresentation = 1, 0
        ds.PhotometricInterpretation = 'MONOCHROME2'
        ds.PixelData = (np.arange(64 * 64) % 4096).astype(np.uint16).tobytes()
        ds.ImagerPixelSpacing = [0.2, 0.2]
        ds.EstimatedRadiographicMagnificationFactor = 1.1
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 'x.dcm')
            ds.save_as(f, enforce_file_format=True)
            img, mm, src = load_cxr(f)
        self.assertAlmostEqual(mm, 0.2 / 1.1)
        self.assertEqual(img.shape, (64, 64))


@unittest.skipUnless(os.environ.get('CXR_SAMPLE'), "set CXR_SAMPLE=<chest X-ray> (needs torchxrayvision)")
class TestRealImage(unittest.TestCase):
    def test_pipeline(self):
        from cxr_ingest import analyse, load_cxr
        img, mm, src = load_cxr(os.environ['CXR_SAMPLE'])
        c = analyse(img, mm, src)
        for k in ('right', 'left', 'trachea'):
            self.assertGreater(c.masks[k].sum(), 1000, k)
        c.zones_confirmed = dict(c.zones_suggested)
        m = PatientLungModel(c.lung_image(), 175, 'M', 40)
        self.assertTrue(3.0 < m.tlc_l < 9.0)
        self.assertTrue(0.012 < m.trachea_d_m < 0.03, m.trachea_d_m)


if __name__ == '__main__':
    unittest.main()
