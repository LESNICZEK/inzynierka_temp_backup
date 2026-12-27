use leduc::cli::{Args, run};

fn main() -> Result<(), String> {
    run(&Args(std::env::args().skip(1).collect()))
}
