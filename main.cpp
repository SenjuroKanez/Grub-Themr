/*
 * grub-palette — GRUB Theme Color Extractor
 * Phase 1: K-Means palette extraction from an image
 *
 * Supports: PPM (P6 binary), BMP (24-bit uncompressed)
 * No external dependencies.
 *
 * Build:   g++ -O2 -std=c++17 -o grub-palette src/main.cpp
 * Usage:   ./grub-palette <image.(ppm|bmp)> [--json] [--k N]
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ─────────────────────────────────────────────
//  Color structures
// ─────────────────────────────────────────────

struct RGB {
    float r, g, b; // [0,1]
};

struct HSL {
    float h, s, l; // h [0,360), s/l [0,1]
};

struct PaletteEntry {
    std::string role;
    RGB color;
    std::string hex;
};

// ─────────────────────────────────────────────
//  Color conversions
// ─────────────────────────────────────────────

HSL rgb_to_hsl(const RGB& c) {
    float mx = std::max({c.r, c.g, c.b});
    float mn = std::min({c.r, c.g, c.b});
    float l  = (mx + mn) / 2.0f;
    if (mx == mn) return {0.0f, 0.0f, l};

    float d = mx - mn;
    float s = (l > 0.5f) ? d / (2.0f - mx - mn) : d / (mx + mn);
    float h = 0.0f;

    if      (mx == c.r) h = (c.g - c.b) / d + (c.g < c.b ? 6.0f : 0.0f);
    else if (mx == c.g) h = (c.b - c.r) / d + 2.0f;
    else                h = (c.r - c.g) / d + 4.0f;

    return {h * 60.0f, s, l};
}

float luminance(const RGB& c) {
    // perceptual luminance
    return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
}

std::string to_hex(const RGB& c) {
    char buf[8];
    int r = std::clamp(static_cast<int>(c.r * 255), 0, 255);
    int g = std::clamp(static_cast<int>(c.g * 255), 0, 255);
    int b = std::clamp(static_cast<int>(c.b * 255), 0, 255);
    snprintf(buf, sizeof(buf), "#%02X%02X%02X", r, g, b);
    return std::string(buf);
}

float color_distance(const RGB& a, const RGB& b) {
    float dr = a.r - b.r;
    float dg = a.g - b.g;
    float db = a.b - b.b;
    return dr*dr + dg*dg + db*db;
}

// ─────────────────────────────────────────────
//  Image loading — PPM (P6) and BMP (24-bit)
// ─────────────────────────────────────────────

struct Image {
    int width, height;
    std::vector<RGB> pixels;
};

Image load_ppm(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file: " + path);

    std::string magic;
    f >> magic;
    if (magic != "P6") throw std::runtime_error("Only P6 (binary PPM) supported.");

    int w, h, maxval;
    f >> w >> h >> maxval;
    f.ignore(1); // skip single whitespace after header

    Image img;
    img.width  = w;
    img.height = h;
    img.pixels.reserve(w * h);

    std::vector<uint8_t> buf(w * h * 3);
    f.read(reinterpret_cast<char*>(buf.data()), buf.size());

    float scale = 1.0f / static_cast<float>(maxval);
    for (int i = 0; i < w * h; ++i) {
        img.pixels.push_back({
            buf[i*3+0] * scale,
            buf[i*3+1] * scale,
            buf[i*3+2] * scale
        });
    }
    return img;
}

Image load_bmp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file: " + path);

    // BMP header
    uint8_t hdr[54];
    f.read(reinterpret_cast<char*>(hdr), 54);
    if (hdr[0] != 'B' || hdr[1] != 'M')
        throw std::runtime_error("Not a BMP file.");

    uint32_t offset = *reinterpret_cast<uint32_t*>(&hdr[10]);
    int w  = *reinterpret_cast<int32_t*>(&hdr[18]);
    int h  = *reinterpret_cast<int32_t*>(&hdr[22]);
    uint16_t bpp = *reinterpret_cast<uint16_t*>(&hdr[28]);

    if (bpp != 24)
        throw std::runtime_error("Only 24-bit uncompressed BMP supported.");

    f.seekg(offset, std::ios::beg);

    // BMP rows are padded to 4-byte boundaries, stored bottom-up
    int row_size = (w * 3 + 3) & ~3;
    Image img;
    img.width  = w;
    img.height = std::abs(h);
    img.pixels.resize(img.width * img.height);

    std::vector<uint8_t> row(row_size);
    for (int y = img.height - 1; y >= 0; --y) {
        f.read(reinterpret_cast<char*>(row.data()), row_size);
        for (int x = 0; x < w; ++x) {
            // BMP stores BGR
            img.pixels[y * w + x] = {
                row[x*3+2] / 255.0f,
                row[x*3+1] / 255.0f,
                row[x*3+0] / 255.0f
            };
        }
    }
    return img;
}

Image load_image(const std::string& path) {
    // Detect format by extension
    std::string ext = path.substr(path.rfind('.') + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

    if (ext == "ppm") return load_ppm(path);
    if (ext == "bmp") return load_bmp(path);
    throw std::runtime_error("Unsupported format: ." + ext + " (use .ppm or .bmp)");
}

// ─────────────────────────────────────────────
//  K-Means clustering
// ─────────────────────────────────────────────

std::vector<RGB> kmeans(const std::vector<RGB>& pixels, int k, int max_iter = 50) {
    // Sample up to 4000 pixels for speed
    std::vector<RGB> samples;
    {
        int step = std::max(1, static_cast<int>(pixels.size()) / 4000);
        for (int i = 0; i < static_cast<int>(pixels.size()); i += step)
            samples.push_back(pixels[i]);
    }

    // K-means++ initialization
    std::mt19937 rng(42);
    std::vector<RGB> centroids;
    {
        std::uniform_int_distribution<int> pick(0, samples.size() - 1);
        centroids.push_back(samples[pick(rng)]);

        for (int i = 1; i < k; ++i) {
            std::vector<float> dist(samples.size());
            float total = 0.0f;
            for (int j = 0; j < static_cast<int>(samples.size()); ++j) {
                float mind = std::numeric_limits<float>::max();
                for (auto& c : centroids)
                    mind = std::min(mind, color_distance(samples[j], c));
                dist[j] = mind;
                total  += mind;
            }
            std::uniform_real_distribution<float> wheel(0, total);
            float r = wheel(rng);
            for (int j = 0; j < static_cast<int>(samples.size()); ++j) {
                r -= dist[j];
                if (r <= 0) { centroids.push_back(samples[j]); break; }
            }
            if (static_cast<int>(centroids.size()) <= i)
                centroids.push_back(samples[pick(rng)]);
        }
    }

    // Iterate
    std::vector<int> labels(samples.size());
    for (int iter = 0; iter < max_iter; ++iter) {
        bool changed = false;

        // Assignment step
        for (int j = 0; j < static_cast<int>(samples.size()); ++j) {
            int best = 0;
            float bestd = std::numeric_limits<float>::max();
            for (int c = 0; c < k; ++c) {
                float d = color_distance(samples[j], centroids[c]);
                if (d < bestd) { bestd = d; best = c; }
            }
            if (labels[j] != best) { labels[j] = best; changed = true; }
        }

        if (!changed) break;

        // Update step
        std::vector<RGB>  sums(k, {0,0,0});
        std::vector<int>  counts(k, 0);
        for (int j = 0; j < static_cast<int>(samples.size()); ++j) {
            sums[labels[j]].r += samples[j].r;
            sums[labels[j]].g += samples[j].g;
            sums[labels[j]].b += samples[j].b;
            counts[labels[j]]++;
        }
        for (int c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                centroids[c] = {
                    sums[c].r / counts[c],
                    sums[c].g / counts[c],
                    sums[c].b / counts[c]
                };
            }
        }
    }

    return centroids;
}

// ─────────────────────────────────────────────
//  Role assignment
//
//  Surface   — darkest color  (GRUB background)
//  Contrast  — lightest color (text readability)
//  Accent    — most saturated (highlights)
//  Primary   — 2nd most saturated
//  Secondary — remaining
// ─────────────────────────────────────────────

std::vector<PaletteEntry> assign_roles(std::vector<RGB> colors) {
    // Sort indices by luminance
    int n = colors.size();
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b){
        return luminance(colors[a]) < luminance(colors[b]);
    });

    int surface_i  = idx.front();
    int contrast_i = idx.back();

    // Find most & 2nd most saturated among the rest
    std::vector<int> mid;
    for (int i : idx)
        if (i != surface_i && i != contrast_i) mid.push_back(i);

    std::sort(mid.begin(), mid.end(), [&](int a, int b){
        return rgb_to_hsl(colors[a]).s > rgb_to_hsl(colors[b]).s;
    });

    int accent_i    = mid.size() > 0 ? mid[0] : surface_i;
    int primary_i   = mid.size() > 1 ? mid[1] : contrast_i;
    int secondary_i = mid.size() > 2 ? mid[2] : primary_i;

    std::vector<PaletteEntry> palette = {
        { "Surface",   colors[surface_i],   to_hex(colors[surface_i])   },
        { "Primary",   colors[primary_i],   to_hex(colors[primary_i])   },
        { "Secondary", colors[secondary_i], to_hex(colors[secondary_i]) },
        { "Accent",    colors[accent_i],    to_hex(colors[accent_i])    },
        { "Contrast",  colors[contrast_i],  to_hex(colors[contrast_i])  },
    };
    return palette;
}

// ─────────────────────────────────────────────
//  Contrast ratio checker (WCAG 2.1)
//  Returns true if text is readable on bg
// ─────────────────────────────────────────────

float wcag_relative_luminance(const RGB& c) {
    auto linearize = [](float v) -> float {
        return (v <= 0.04045f) ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
    };
    return 0.2126f * linearize(c.r)
         + 0.7152f * linearize(c.g)
         + 0.0722f * linearize(c.b);
}

float contrast_ratio(const RGB& fg, const RGB& bg) {
    float l1 = wcag_relative_luminance(fg);
    float l2 = wcag_relative_luminance(bg);
    if (l1 < l2) std::swap(l1, l2);
    return (l1 + 0.05f) / (l2 + 0.05f);
}

// ─────────────────────────────────────────────
//  Output helpers
// ─────────────────────────────────────────────

void print_pretty(const std::vector<PaletteEntry>& palette,
                  const RGB& surface) {
    std::cout << "\n┌─────────────────────────────────────────┐\n";
    std::cout << "│     grub-palette — Extracted Colors      │\n";
    std::cout << "└─────────────────────────────────────────┘\n\n";

    for (const auto& e : palette) {
        float cr = contrast_ratio(e.color, surface);
        std::string warn = (cr < 4.5f && e.role != "Surface")
                           ? "  ⚠ low contrast (" + [&]{
                                 std::ostringstream os;
                                 os.precision(1);
                                 os << std::fixed << cr;
                                 return os.str();
                             }() + ":1)"
                           : "";

        std::cout << "  " << std::left;
        std::cout.width(12); std::cout << e.role;
        std::cout << e.hex << warn << "\n";
    }

    std::cout << "\n  -- theme.txt mapping --\n";
    for (const auto& e : palette) {
        std::cout << "  " << std::left;
        std::cout.width(28);

        std::string key;
        if      (e.role == "Surface")   key = "desktop-color:";
        else if (e.role == "Primary")   key = "item_color:";
        else if (e.role == "Secondary") key = "selected_item_color:";
        else if (e.role == "Accent")    key = "item_pixmap_style:";
        else if (e.role == "Contrast")  key = "title_color:";
        std::cout << key << e.hex << "\n";
    }
    std::cout << "\n";
}

void print_json(const std::vector<PaletteEntry>& palette,
                const RGB& surface) {
    std::cout << "{\n";
    std::cout << "  \"palette\": [\n";
    for (int i = 0; i < static_cast<int>(palette.size()); ++i) {
        const auto& e = palette[i];
        float cr = contrast_ratio(e.color, surface);
        std::cout << "    {\n";
        std::cout << "      \"role\": \""            << e.role << "\",\n";
        std::cout << "      \"hex\": \""             << e.hex  << "\",\n";
        std::cout << "      \"r\": "  << static_cast<int>(e.color.r*255) << ",\n";
        std::cout << "      \"g\": "  << static_cast<int>(e.color.g*255) << ",\n";
        std::cout << "      \"b\": "  << static_cast<int>(e.color.b*255) << ",\n";
        std::cout << "      \"contrast_vs_surface\": ";
        std::cout.precision(2);
        std::cout << std::fixed << cr << "\n";
        std::cout << "    }" << (i+1 < static_cast<int>(palette.size()) ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
}

// ─────────────────────────────────────────────
//  Entry point
// ─────────────────────────────────────────────

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: grub-palette <image.ppm|bmp> [--json] [--k N]\n";
        std::cerr << "  --json    Output as JSON\n";
        std::cerr << "  --k N     Number of clusters (default 5, min 3, max 12)\n";
        return 1;
    }

    std::string path    = argv[1];
    bool        as_json = false;
    int         k       = 5;

    for (int i = 2; i < argc; ++i) {
        if (std::string(argv[i]) == "--json") as_json = true;
        if (std::string(argv[i]) == "--k" && i+1 < argc)
            k = std::clamp(std::stoi(argv[i+1]), 3, 12);
    }

    try {
        Image img = load_image(path);

        if (!as_json) {
            std::cerr << "  Loaded: " << img.width << "x" << img.height
                      << " (" << img.pixels.size() << " pixels)\n";
            std::cerr << "  Running k-means (k=" << k << ")...\n";
        }

        auto centroids = kmeans(img.pixels, k);
        auto palette   = assign_roles(centroids);

        RGB surface_color = palette[0].color; // Surface is always index 0

        if (as_json) print_json(palette, surface_color);
        else         print_pretty(palette, surface_color);

    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
