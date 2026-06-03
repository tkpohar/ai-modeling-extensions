from setuptools import setup, find_packages

setup(
    name="ai-modeling-extensions",
    version="1.0.0",
    author="Tanvai Pohare",
    author_email="tanvaipohare0412@gmail.com",
    description="Extended IS notation toolkit for modeling AI-enabled information systems",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/tkpohar/ai-modeling-extensions",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "matplotlib>=3.7",
        "networkx>=3.0",
        "numpy>=1.24",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "pytest-cov>=4.0"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Education",
    ],
)
