"""Data provenance and search-metric guardrails; tiny fixtures only."""
import io
import unittest
import numpy as np
from retrieval.rna_scale_data import candidate,records,fold_command
from retrieval.rna_scale_ann import grid_task,quality,search


class ScaleTests(unittest.TestCase):
    def test_rnafold_parallel_argument_is_attached(self):
        import subprocess
        command=fold_command(2)
        self.assertIn('--jobs=2',command)
        completed=subprocess.run(command,input='>fixture\n'+('ACGU'*8)+'\n',text=True,capture_output=True)
        self.assertEqual(completed.returncode,0,completed.stderr)
        self.assertIn('fixture',completed.stdout)

    def test_window_is_real_subsequence_and_parent_alias_stable(self):
        sequence="ACGU"*30
        a,reason=candidate("URS123_9606 description",sequence)
        b,_=candidate("URS123_10090 alias",sequence.replace("U","T").lower())
        self.assertIsNone(reason)
        self.assertEqual(a[:6],b[:6])
        self.assertEqual(a[4],sequence[a[3]:a[3]+31])
        self.assertEqual(candidate("id","N"+sequence)[1],"ambiguous_bases")
        self.assertEqual(candidate("id","ACGU")[1],"short")

    def test_multiline_fasta_retains_sequence(self):
        data=io.StringIO(">id1 desc\nACGU\nAC\n>id2\nGG\n")
        self.assertEqual(list(records(data)),[("id1 desc","ACGUAC"),("id2","GG")])

    def test_task_grid_and_id_overlap(self):
        self.assertEqual(grid_task(1),(100000,0,"hnsw16"))
        self.assertEqual(grid_task(36),(1000000,2,"ivflarge"))
        score=quality(np.array([[1,2,3,4]]),np.array([[4,3,6,7]]))
        self.assertEqual(score["mean"],.5)

    def test_native_hnsw_seed_and_ivf_binding(self):
        import faiss
        faiss.omp_set_num_threads(1)
        x=np.eye(128,dtype=np.float32)
        flat=faiss.IndexFlatIP(128);flat.add(x)
        hnsw=faiss.IndexHNSWFlat(128,16,faiss.METRIC_INNER_PRODUCT)
        rng=faiss.RandomGenerator(42);hnsw.hnsw.rng=rng
        hnsw.add(x);hnsw.hnsw.efSearch=100
        self.assertEqual(int(search(flat,x[:1],10)[0][0,0]),0)
        self.assertEqual(int(search(hnsw,x[:1],10)[0][0,0]),0)
        ivf=faiss.IndexIVFFlat(faiss.IndexFlatIP(128),128,2,faiss.METRIC_INNER_PRODUCT)
        ivf.cp.seed=42;ivf.train(x);ivf.add(x);ivf.nprobe=2
        self.assertEqual(int(search(ivf,x[:1],10)[0][0,0]),0)


if __name__=="__main__":unittest.main()
