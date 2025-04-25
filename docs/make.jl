using TCI_TDVP
using Documenter

DocMeta.setdocmeta!(TCI_TDVP, :DocTestSetup, :(using TCI_TDVP); recursive=true)

makedocs(;
    modules=[TCI_TDVP],
    authors="lovemy569",
    sitename="TCI_TDVP.jl",
    format=Documenter.HTML(;
        canonical="https://lovemy569.github.io/TCI_TDVP.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo="github.com/lovemy569/TCI_TDVP.jl",
    devbranch="main",
)
