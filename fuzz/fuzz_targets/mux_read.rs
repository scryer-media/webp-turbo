#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|input: &[u8]| {
    webp_turbo::fuzzing::mux_read(input);
});
