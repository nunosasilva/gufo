# Text provider option validation

`TextProvider` (`src/ext/text.hpp`) gains `validate_options`, an optional
callback that checks explicit provider option values before any model file is
opened. The serve check-only path calls it before a missing model can be
downloaded or installed; providers that leave it null keep their previous
behavior.

The callback receives `ParsedOptions` and a `std::string*` error (nullable) and
returns false with the error set for an invalid value. Existing aggregate
initializers keep compiling; extensions using the struct must be rebuilt
against the new header.
