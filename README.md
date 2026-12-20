# ranker

project to create a ranker model for the Stage 2
in a 3 part recommendation system.  Part 1 is
the Two-tower bi-encoder + Scann or USearch for retrieval.
Part 2 is the ranker (list-wise cross-encoder) in this project.
Part 3 is the reranker (fine-tuned pretrained list-wise cross-encoder).

This project creates and trains a ranker from the Jax AI Stack + Rax.
It has a few options for MLOps training pipelines including a kubeflow
pipeline, an xmanager pipeline, and a bash/python pipeline for use on Kaggle GPUs.

The project also has 

export_src: 

a python tree for exporting the trained model checkpoint into a 
tensorflow saved model

inference_src: 

a rust tree for end-to-end inference.

Added recently are files to run Antigravity agents, one specifically to create the
post training analysis script.   The idea was to learn how to write an
agent that could write the equivalent of post_training_analysis.rs.

The other recommender projects that this ranker is part of:
```
part 1 can be found at:
https://github.com/nking/recommender_systems.git
and
https://github.com/nking/retrieval.git

part 3 can be found at:
https://github.com/nking/reranker.git
```

A Kaggle notebook has been made to train this project's models 
on Kaggle T4x2 GPUs:
    https://www.kaggle.com/code/nicholeasuniquename/ranker-cross-encoder-w-gatv2/
and the saved checkpoint and exported saved model are present in
this project's src/test/resource branch

To initialize this project's data structures, you need to clone
the recommender_systems github project in a sibling directory,
then use the following scripts to generate data and copy it to ranker:
```
   pre_training_data.sh
   pre_training_data_copy_to_ranker.sh
   post_training.sh
   post_training2.sh
```
 note that those are tailored to the results from having run
 src/test/python/movie_lens_tfx/run_kaggle_pipelines.py to train a model.
Then when have those data in this project,
   initialize the tmp_mounts directory:
     python3 scripts/init-tmp_mounts.py

see "Running the code" below.

The Jetbrains RustRover IDE is a great IDE to use with this
project not only for Rust used in inference_src branch, but
for Python (as a plugin) used in the other branches.

The Google Antigravity-IDE was used for writing and running agent code..

Gemini was heavily used throughout this project.

--------------------------------------------------
some details about the ranker model
```

- base layer is an instance of jraphx.nn.GATv2Conv
  which is the jraphx implementation of the
  Brody, Alon, Yahav "How Attentive are Graph Attention Networks"
  model called "Universal Graph Attention".
  - has dynamic attention that is dependent upon the query.
  - runtime complexity is O(V*F + E*F) where
    V is number of nodes, E is number of edges and F is number of
    features.
  - The model takes in a user's query graph which is the user query
    enriched by the user's watch history and candidate movies.
    During training, the candidate movies are built from negatives for the
    constrastive listwise learning.
    During inference, the candidate movies are given from the retrieval
    stage of the recommendation system.

    The GATV2 takes the embeddings created by the bi-encoder and
    takes the ratings (from the dataloader entries of [user_id, movie_id, rating, timestamp])
    as edge attributes, and learns a weight matrix
    over a specified number of hops in the query graph network
    nodes, and learns an edge weight matrix, and learns the attention
    that node_i pays to node_j.
    The learning is about interactions between elements in the embeddings
    rather than interactions between ids, and so the results are inductive
    and can be applied to inputs that have not been seen before.

    The GATv2 is followed by a 2-layer MLP with output dimension 1 in order
    to produce scores for each candidate.

    The results are useful relative to the input graph, that is, for ranking
    the candidates of the user query.
```

```
  TODO: considering a CliffordNet version, but it needs
        upstream of it, a bi-encoder that uses geometric algebra
        to make query (=user) bi-vectors and candidate (=movie) bi-vectors,
        and it requires adaptations to the retrieval code including storage in ScANN or Usearch.
        - this Geometric Algebra (GA) cross encoder would have layers:
          (1) a geometric product layer to characterize the interaction
             where the GP is dot product + wedge product between a
             query and candidate bi-vectors
          (2) a linear layer to characterize scaling and shear and also
              an adapter between the output of layer 1 and input of layer 3
          (3) a rotor layer to characterize rotation of embedding axes
              and replace the GATv2 attention.
        presumably I can use a smaller number of axes in the
          input bi-vector embeddings (n=6 bi-vector as comparable to the 
          length=16 euclidean vector, considering the combinatorial C(n, 2))
          and get a more expressive result for similar final runtime complexity
          and space complexity.
          ==> that the runtime and space complexities are of same order as
              the prototype GraphRanker means that the geometric algebra
              cross-encoder model, like the GraphRanker GATv2 cross-encoder
              model would benefit from several times faster training with accelerators
```
--------------------------------------------------

project directory hierarchy:

```text

├── src                                 # ranker source code tree
│   ├── drafts
│   │   └── python
│   │       └── movie_lens_ranker
│   ├── main
│   │   └── python
│   │       └── movie_lens_ranker
│   └── test
│       ├── python
│       │   └── movie_lens_ranker
│       └── resources
│           ├── checkpoint-bucket
│           ├── data
│           └── model_repositories
│
├── deploy                                     # Yaml Files (No executable code)
│   ├── compose                                # Local Docker Compose configurations
│   │   ├── docker-compose-dbs.yaml            # the 3 database containers used in ranker tests
│   │   ├── docker-compose-TFS.yaml            # TFS hosting of the tower Query model and Ranker model
│   │   ├── docker-compose-reranker-cpu.yaml   # triton hosting of the SFT LLM reranker
│   │   ├── docker-compose-TFS-candidate.yaml  # TFS hosting of the tower Candidate model
│   └── k8s                        # Native Kubernetes definitions
│       ├── rbac.yaml              # Role & RoleBindings
│       ├── dbs.yaml               # Manifests for your local DBs (replacing compose)
│       ├── app-runner.yaml
│       ├── kind-cluster.yaml
│       ├── secrets.yaml
│       └── train_job.yaml         # Kubeflow Trainer v2 YAML template
│
├── orchestration                       # Python Advanced Launchers & Runners
│   ├── k8s
│   │   ├── run_app.sh                  # Bash script to use kubectl to run cluster, dbs, and app-runner
│   │   ├── run_app_trainer.sh          # Bash script to use kubectl to run cluster, dbs, and Trainer v2
│   │   ├── run_app_trainer.py          # Python kubectl, kind, k8s to run cluster, dbs, and Trainer v2
│   │   ├── run_app_trainer_kfp.py      # Python script to build/run KFP pipeline
│   │   └── util_*.py                   # Python utility scripts for kind, k8s, and KFP calls
│   └── xmanager                        # Xmanager and Docker files
│       └── launcher_pipeline.py        # XManager script (xm_local + docker socket)
│
├── docs
│   ├── misc
│   └── mlops                      # Design and Analysis documentation
│       └── model_analysis
│
├── export_src                     # tree to export trained ranker model
│   ├── main
│   │   └── python
│   │       └── movie_lens_ranker_export
│   ├── test
│   │   ├── python
│   │   │   └── movie_lens_ranker_export
│   │   └── resources
│   ├── pyproject.toml
│   └── README.txt
│
├── inference_src                           # code for the end-to-end inference using rust
│   ├── Cargo.lock
│   ├── Cargo.toml                          # Cargo workspace root
│   ├── main
│   │   └── rust                            # `inference_engine`
│   │       ├── config
│   │       ├── proto
│   │       ├── src
│   │       │    ├── lib.rs                        # list modules and tests
│   │       │    └── reranker_prompt_formatter.rs  # thin bridge `UserHistory` -> `reranker_prompt
│   │       ├── build.rs
│   │       ├── Cargo.toml                         # depends on `reranker_prompt`
│   │       └── README.txt
│   ├── reranker_prompt                            # lean crate, used locally and wheel is used in python
│   │   ├── src
│   │   │   ├── lib.rs
│   │   │   ├── movie_catalog.rs              # Reads (movie_id, title, genres) from movies.parquet
│   │   │   ├── movie_tiers.rs                # Reads movie_tiers.json (NDJSON)
│   │   │   ├── python_bindings.rs            # Compiled only with `--features python`
│   │   │   └── reranker_prompt_formatter.rs  # Core formatter + minijinja + rayon
│   │   └── Cargo.toml
│   ├── test
│   │   └── rust
│   │       ├── resources
│   │       └── test
│   ├── pyproject.toml                      # builds lean `reranker_prompt` wheel (glibc 2.39)
│   └── requirements.txt
│
├── scripts/                            # Operational Bash/Utility Scripts
├── Dockerfile_*                        # Image Dockerfiles
├── *.sh                                # various handy scripts
├── LICENSE
├── pyproject.toml
├── pytest.ini
├── r3.txt
├── README.md
├── requirements*.txt                  # Python application dependencies
│── todo.txt
│
│  #### =================== Antigravity files ========================= ####
├── .geminiignore                                      # Indexing noise reduction (not a security boundary)
├── AGENTS.md                                          # Lean repo-wide engineering constitution
├── antigravity_prompts/
│   └── post_training_analysis.md                      # build post_training_analysis_by_agent.rs (pta)
├── reference/
│   └── retrieval_post_training_analysis.py            # Authoritative Stage-1 Python parity reference
├── .agents/
│   ├── hooks.json                                     # Portable PreToolUse + SessionStart guardrails
│   ├── clean_room_policy.json                         # Repo-relative read/shell deny policy
│   ├── scripts/
│   │   ├── clean_room_guard.py                        # Fail-closed PreToolUse hook (file + shell guards)
│   │   └── clean_stale_pta_artifacts.sh               # Purges stale target/*/deps/post_training_analysis*
│   ├── rules/                                         # SHARED rules (flat directory)
│   │   ├── google-testing-best-practices.md           # Fundamental Google unit testing rules
│   │   ├── rust-polars-plotters.md                    # Rust / Polars 0.54 / Tokio / Plotters constraints
│   │   ├── recsys-metrics-math.md                     # RecSys metric & hypersphere definitions
│   │   └── comparison-schema-contract.md              # Downstream compare_post_training_analysis contract
│   ├── skills/                                        # SHARED reusable workflows
│   │   ├── cold-start-movies-simulation-recipe/
│   │   │   └── SKILL.md
│   │   └── cold-start-users-simulation-recipe/
│   │       └── SKILL.md
│   └── agents/                                        # Custom Agents (mainAgent + subagent symmetry)
│       ├── pta-builder/
│       │   ├── agent.md                               # Binds shared (//) + private (relative) customizations
│       │   ├── rules/
│       │   │   └── pta-write-scope.md                 # Strict write-scope & clean-room boundary
│       │   └── skills/
│       │       ├── rust-eval-verification/
│       │       │   ├── SKILL.md
│       │       │   └── scripts/verify_eval_suite.sh   # Stale cleanup + write-scope + cargo tests
│       │       └── python-parity-audit/
│       │           └── SKILL.md
│       └── test-auditor/
│           └── agent.md                               # Read-only Google-testing & math/schema reviewer
└── inference_src/
    └── test/rust/test/
        └── post_training_analysis_by_agent.rs         # Generated target file

```


--------------------------------------------------
to install rust:

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y

# Source the cargo environment (makes 'cargo' available in current shell)
source $HOME/.cargo/env

to compile the rust code while developing (editable install will pick up the compiled changes):
maturin develop

-TODO: make changes to orchestrators to include rust

--------------------------------------------------
Note that some of the software stack requires the OS to be linux.
The code was developed and run on amd64 architecture.  

Instructions:
```
  set up a virtual environment using conda or virtualenv
  with python version 3.12 
     e.g. conda create --name ranker_py312 python=3.12
  
  activate the virtual environment
     e.g. conda activate ranker_py312
```

Running the code:
- there is a unittest called test_Ranker.py which is an integration
  test of app_runner for a single process single host environment.
  see Running Unit Tests below

- there is a multi-host, multi-process script in
  xmngr/launcher_pipeline.py
  it requires a separate venv to install xmanager into.
  see scripts/init_xmanager_venv.sh

  see Running xmanager launch below

- there is a script to setup and run a k8s cluster using kind
  see Running k82/kind below

- there is a Kubeflow Pipeline (KFP) to run the code
  see Running KFP below

-----------------------------------------------------------------------
For all means of running the code, these are the first steps

(1) generate the data:  
```
    The data are only present as DVC commits because some are
    large files.  The files can be recreated following notes
    in src/test/resources/README.txt
    TODO: reconsider committing them in this project
```

(2) install the dependencies:  
    see scripts/init_ranker_venv.sh 

(3) install docker or equivalent and start it:  
    see https://download.docker.com and instructions

(4) prepare input data from step (1) for reading by local blob storage: 
```
    cd tmp_mounts
    sh < prep_for_tests.sh
```

(5) there are a couple of ways to start the services depending on what
    the goal is: 

    (a) to run test_Ranker.py or the xmanager pipeline 

        you can start the db services alone:

           docker compose --project-directory . -f deploy/compose/docker-compose-dbs.yaml up -d --build

        then run the tests 

        then when done: 

           docker compose down 

    (b) to build the container images for the dbs and the GraphRanker app:  

            docker compose --project-directory . -f deploy/compose/docker-compose.yaml build app  

        or   

            docker compose --project-directory . -f deploy/compose/docker-compose.yaml build --no-cache app  

```
    NOTE that once the app image is built, no need to rebuild the image. 
    changing parameters in the docker-compose*.yaml can be run with: 
       docker compose up -d 
    if you update code in the app service: 
       docker compose up -d --build 
    if have trouble cleaning up networks use 
       docker compose down 
       docker compose up -d 
```

    (3) after testing the cpu image, one can build the gpu image (or
        build it grom start and tes with it)
```
        to build the container images for the dbs and the GPU GraphRanker app:  
            docker compose --project-directory . -f deploy/compose/docker-compose-gpus.yaml build app  
        to check that needed libraries were loaded:
            docker run --rm --gpus all --entrypoint python3 ranker-app-gpu:local -c 'import jax; print("Platform:", jax.lib.xla_bridge.get_backend().platform); import nvidia.cusparse; print("cuSPARSE loaded successfully!")'
            docker run --rm --entrypoint python3 ranker-app-gpu:local -c "
```

```
try:
    import nvidia.cusparse
    import nvidia.cublas
    import jax
    print('SUCCESS: All NVIDIA math libraries and JAX are successfully installed in the image!')
except ImportError as e:
    print('FAILED: Missing libraries:', e)
```

-----------------------------------------------------------------------
Running Unit Tests:

* activate the ranker venv
* make sure the data are built and container images are built, following
* instructions above
* run the db containers:
*    docker compose --project-directory . -f deploy/compose/docker-compose-dbs.yaml up -d

*Local testing: 
* pycharm: 
    using right click menu, mark the source tree directory: 
      src/main/python 
    using right click menu, mark the test tree directory: 
      src/test/python/movie_lens_ranker 
    then pycharm tests will correctly resolve paths. 

* bash or other shell environment: 
    python and pytest can be used from the project's base
    directory

-----------------------------------------------------------------------
Running xmanager launcher:

- activate the xmanager venv
      to create: follow steps in scripts/init_xmanager_venv.sh

- make sure the data are built and container images are built, following
  instructions above

- cd to project base directory (this directory) 

- bring up the db services with:  
      docker compose --project-directory . -f deploy/compose/docker-compose-dbs.yaml up -d 

  cd orchestration/xmanager  
      xmanager launch launcher_pipeline.py -- --xm_db_yaml_config_path=db_config.yaml  

  NOTE: on a single CPU, it is better to run using jax process count = 1
  due to expenses of context switching and communication overhead for this app.  
  The xmanager launcher_pipeline.py script tests that the code
  would still function correctly if 2 of the CPU's cores are used.

  Note: on a computer with 32 GB RAM and a 2.8GHz processor with 4 cores
     this will take 45 minutes.
     (if num_process is set to 1 and the XLA flag xla_force_host_platform_device_count
     is set to 1, it will take 7 minutes)

-----------------------------------------------------------------------
Running k8s/kind/KFP scripts:

- cd to project's base directory (this directory)

- make sure the db service images and the app image are built
  and that the main app image is tagged. by default ranker should be tagged latest
  but if not:  

  docker build -t ranker-app:local -f Dockerfile_cpu .  

- cd orchestration/k8s 

  ./run_app.sh  

  or 
  ./run_app_trainer.sh  

  or 
  python3 run_app_trainer.py  

  or 
  python3 run_app_trainer_kfp.sh  

---------------------------------------------------------------------------------------
Training the model after training the TwoTowerDNN in recommender_systems github project
---------------------------------------------------------------------------------------
(1) train on kaggle using the notebook
    https://www.kaggle.com/code/nicholeasuniquename/ranker-cross-encoder-w-gatv2/
    download outputs to a local directory an upzip them

(2) view plotting curves
    edit export_src/test/python/movie_lens_ranker_export/test_plot_training_curves.py
    for the local trained directory
    note that you'll have to a conda environment with tf activated.
    run the script and it will produce the train, val, test pngs for a first
    look at the model fits.

(3)  if the model looks good, export it to ./bin/savedmodels/1
     edit for input path and run export_src/test/python/movie_lens_ranker_export/test_export.py

(4)  copy the directory  ./bin/savedmodels/1 recursively to
      src/test/resources/model_repositories/saved_model_formats/cross-encoder/graph-ranker/<next_version_number>

(5) run post training analysis
```
    use the deploy/compose scripts to serve the models:
        docker compose --project-directory . -f deploy/compose/docker-compose-TFS.yaml up -d
        docker compose --project-directory . -f deploy/compose/docker-compose-TFS-candidate.yaml up -d
        docker compose --project-directory . -f deploy/compose/docker-compose-reranker-cpu.yaml up -d
    edit r_ver in method test_analysis of inference_src/test/rust/test/post_training_analysis.rs
    and run that script
    output will be to directory ./bin/post_training_analysis_q01_r0<your_version_number>
```
(6) to compare to a previous model,
     edit the version variables at the top of method test_compare_two_runs
        is inference_src/test/rust/test/compare_post_training_analysis.rs

(7) write the inputs needed for reranker model:
```
    modify r_ver in the new method of the impl of Harness in script
    inference_src/test/rust/test/write_reranker_parquet.rs
    and run the script.
    it writes output to ./bin/
    then edit ./copy_to_reranker.sh for VER variable and run ./copy_to_reranker.sh
    to copy those files to the reranker directory
    (assuming that reranker is located ../reranker, that is, next to this directory)
```

-----------------------------------------------------------------------
Building the rust py03 bindings reranker prompt wheel
-----------------------------------------------------

   for use here in inference and in project reranker

   for training to keep the prompt processing the
   same for train and inference.

   *NOTE: after any change to Cargo.toml run from inference_src
       cargo check -p reranker_prompt --features python

to build the wheel on your computer:

    cd inference_src

    make sure the project venv is activated.
        e.g. conda create -n reranker_prompt python=3.12 -y && conda run -n reranker_prompt pip install -e .
             conda activate reranker_prompt

    The following 2 lines only need to be done once in directory inference_src:
      pip install "maturin[patchelf]>=1.14" ziglang
      cargo install cargo-zigbuild

    # Build release wheel targeting Kaggle's glibc 2.39 and Python 3.12+ (abi3)
    maturin build --release --locked --zig --compatibility manylinux_2_39

    # Check the output wheel and size
    ls -lh target/wheels/reranker_prompt-*.whl

    # Copy into your sibling reranker repo (clean old wheels first so the glob matches one file)
    for example, if reranker is a sibling directory to the ranker project:
        rm -f ../../reranker/wheels/reranker_prompt-*.whl
        cp target/wheels/reranker_prompt-*manylinux*.whl ../../reranker/wheels/

```
   To update the reranker conda install so it will have the wheel too:
   conda deactivate
   cd ../../reranker
   # With your `reranker` conda env activated:
   conda activate reranker
   python -m pip install --force-reinstall --no-deps wheels/reranker_prompt-*.whl
```

   # Verify the import and check where it loaded from
```
   python -c "import reranker_prompt; print(reranker_prompt.__file__, reranker_prompt.RerankerPromptFormatter.candidate_labels(5))"

   the result will be:
       ['A', 'B', 'C', 'D', 'E']

   subsequent re-builds of the wheel and copies to reranker/wheels/
   can use this for the reinstall in the conda environment in the reranker directory:
       pip install --force-reinstall --no-deps -e .
```
