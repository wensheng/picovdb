//! Storage and cosine search core of picovdb, free of any Python dependency.

mod ann;
mod error;
pub mod kernel;
mod matrix;
pub mod npy;
mod store;

pub use ann::{set_threads as set_faiss_threads, AVAILABLE as HAS_FAISS};
pub use error::{Error, Result};
pub use kernel::Hit;
pub use store::{AnnConfig, Paths, RebuildMode, Store, StoreOptions, Upserted};
