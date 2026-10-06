from setuptools import find_packages, setup


setup(
    name="rna-model-runtime",
    version="1.0.0",
    description="Self-contained inference runtime for the SMRTnet RNA retrieval model",
    license="MIT",
    license_files=("LICENSE",),
    packages=find_packages(),
    package_data={"smrtnet.LM_Mol": ["bert_vocab.txt"]},
    include_package_data=True,
    python_requires=">=3.10,<3.13",
)
