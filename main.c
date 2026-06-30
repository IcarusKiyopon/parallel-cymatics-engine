#include "raylib.h"
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <omp.h>

// Fallback just in case standard math headers omit M_PI
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define WIDTH 256
#define HEIGHT 256
#define GRID_SIZE (WIDTH * HEIGHT)

// --- 1. THE PHYSICS SOLVER MODULE ---
typedef struct {
    float *h_next;  // h^{n+1}
    float *h_curr;  // h^n
    float *h_prev;  // h^{n-1}
    float c2;       // Base wave speed squared
    float gamma;    // Linear damping (viscosity)
    float beta;     // Cubic nonlinearity (pattern stabilization)
    float gamma_p;  // Parametric forcing amplitude
    float omega;    // Parametric forcing angular frequency
} FaradaySolver;

FaradaySolver* InitSolver(float c2, float gamma, float beta, float gamma_p, float freq) {
    FaradaySolver *s = (FaradaySolver*)malloc(sizeof(FaradaySolver));
    s->h_next = (float*)calloc(GRID_SIZE, sizeof(float));
    s->h_curr = (float*)calloc(GRID_SIZE, sizeof(float));
    s->h_prev = (float*)calloc(GRID_SIZE, sizeof(float));
    
    s->c2 = c2;
    s->gamma = gamma;
    s->beta = beta;
    s->gamma_p = gamma_p;
    s->omega = 2.0f * M_PI * freq;
    
    // Seed with high-frequency background noise to break perfect equilibrium instantly
    srand(time(NULL));
    for (int i = 0; i < GRID_SIZE; i++) {
        s->h_curr[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
        s->h_prev[i] = s->h_curr[i];
    }
    return s;
}

void UpdateSolver(FaradaySolver *s, float dt, float time) {
    float time_factor = 1.0f / (1.0f + s->gamma * dt);
    float prev_weight = 1.0f - s->gamma * dt;
    float dt2 = dt * dt;
    
    // Parametric excitation: vertical container shaking modulates effective gravity/wave speed
    float effective_wave_speed = s->c2 + s->gamma_p * cosf(s->omega * time);
    
    // HPC UPGRADE: OpenMP Multi-threading for the physics solver
    #pragma omp parallel for
    for (int y = 1; y < HEIGHT - 1; y++) {
        int row = y * WIDTH;
        int row_up = (y - 1) * WIDTH;
        int row_down = (y + 1) * WIDTH;
        
        for (int x = 1; x < WIDTH - 1; x++) {
            int idx = row + x;
            
            // Discrete 5-point Laplacian stencil
            float laplacian = s->h_curr[idx + 1] + 
                              s->h_curr[idx - 1] + 
                              s->h_curr[row_down + x] + 
                              s->h_curr[row_up + x] - 
                              4.0f * s->h_curr[idx];
            
            float hc = s->h_curr[idx];
            float hp = s->h_prev[idx];
            
            // Explicit integration step including the cubic nonlinear dampening
            s->h_next[idx] = (2.0f * hc - hp * prev_weight + 
                              dt2 * (effective_wave_speed * laplacian) - 
                              dt2 * s->beta * (hc * hc * hc)) * time_factor;
        }
    }
    
    // Enforce Solid Wall Boundary Conditions (Neumann Boundary Conditions: Zero Gradient)
    for (int x = 0; x < WIDTH; x++) {
        s->h_next[x] = s->h_next[WIDTH + x];
        s->h_next[(HEIGHT - 1) * WIDTH + x] = s->h_next[(HEIGHT - 2) * WIDTH + x];
    }
    for (int y = 0; y < HEIGHT; y++) {
        s->h_next[y * WIDTH] = s->h_next[y * WIDTH + 1];
        s->h_next[y * WIDTH + (WIDTH - 1)] = s->h_next[y * WIDTH + (WIDTH - 2)];
    }
    
    // Fast Pointer Swap (O(1) step forward in time)
    float *temp = s->h_prev;
    s->h_prev = s->h_curr;
    s->h_curr = s->h_next;
    s->h_next = temp;
}

// --- 2. MAIN APPLICATION AND RENDER LOOP ---
int main(void) {
    // Upscaling screen resolution
    const int scale = 3;
    const int screenWidth = WIDTH * scale;
    const int screenHeight = HEIGHT * scale;

    InitWindow(screenWidth, screenHeight, "HPC Cymatics - Faraday Waves & Navier-Stokes Analogue");
    SetTargetFPS(60);

    // High instability parameters optimized to rapidly generate crisp standing patterns
    FaradaySolver *solver = InitSolver(4.0f, 0.12f, 2.5f, 7.5f, 10.0f);
    
    // Using calloc to ensure the 1-pixel un-rendered border remains clean black
    Image screenImage = {
        .data = calloc(GRID_SIZE, sizeof(Color)),
        .width = WIDTH,
        .height = HEIGHT,
        .mipmaps = 1,
        .format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8
    };
    Color *pixels = (Color *)screenImage.data;
    Texture2D texture = LoadTextureFromImage(screenImage);

    float total_time = 0.0f;
    float dt = 0.008f; // Small, discrete temporal step to guarantee numerical convergence
    float visual_gain = 3.5f;

    while (!WindowShouldClose()) {
        
        // --- Interactive User Controls ---
        if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
            Vector2 mousePos = GetMousePosition();
            int mx = (int)(mousePos.x / scale);
            int my = (int)(mousePos.y / scale);
            
            if (mx > 3 && mx < WIDTH - 3 && my > 3 && my < HEIGHT - 3) {
                for (int dy = -3; dy <= 3; dy++) {
                    for (int dx = -3; dx <= 3; dx++) {
                        int idx = (my + dy) * WIDTH + (mx + dx);
                        solver->h_curr[idx] += ((float)rand() / RAND_MAX) * 0.5f; 
                    }
                }
            }
        }
        
        if (IsKeyDown(KEY_UP))    solver->omega += 0.05f;
        if (IsKeyDown(KEY_DOWN))  solver->omega -= 0.05f;
        if (IsKeyDown(KEY_RIGHT)) solver->gamma_p += 0.05f;
        if (IsKeyDown(KEY_LEFT))  solver->gamma_p -= 0.05f;

        // Run two calculation steps per frame to keep wave kinetics fast
        UpdateSolver(solver, dt, total_time);
        total_time += dt;
        UpdateSolver(solver, dt, total_time);
        total_time += dt;

        // --- High-Fidelity 3D Liquid Rendering ---
        #pragma omp parallel for
        for (int y = 1; y < HEIGHT - 1; y++) {
            for (int x = 1; x < WIDTH - 1; x++) {
                int i = y * WIDTH + x;
                float height = solver->h_curr[i];
                
                // 1. Calculate surface normal via central difference
                float dx = (solver->h_curr[i + 1] - solver->h_curr[i - 1]) * 0.5f;
                float dy = (solver->h_curr[i + WIDTH] - solver->h_curr[i - WIDTH]) * 0.5f;
                
                // Normalize the normal vector (N)
                float normal_z = 0.15f; // Tweak this for steeper/shallower shadow contrast
                float len = sqrtf(dx*dx + dy*dy + normal_z*normal_z);
                float nx = -dx / len;
                float ny = -dy / len;
                float nz = normal_z / len;
                
                // 2. Lighting (Blinn-Phong model)
                // Light vector (L) simulating a low-angle sun from the top-left
                float lx = 0.707f, ly = 0.707f, lz = 0.0f; 
                
                // Diffuse shading (base illumination against the waves)
                float diffuse = nx*lx + ny*ly + nz*lz;
                diffuse = (diffuse > 0.0f) ? diffuse : 0.0f;
                
                // Specular shading (the bright glint)
                // Half-vector (H) = normalize(Light + View). View is straight down (0,0,1).
                float hx = 0.577f, hy = 0.577f, hz = 0.577f; 
                float spec_angle = nx*hx + ny*hy + nz*hz;
                spec_angle = (spec_angle > 0.0f) ? spec_angle : 0.0f;
                
                // Tighten the highlight by raising to the 8th power
                float spec = spec_angle * spec_angle;
                spec *= spec; 
                spec *= spec; 
                
                // 3. Color mapping
                // Map the height to a normalized 0.0 - 1.0 range so colors never plunge below zero
                float color_val = (height * visual_gain * 0.5f) + 0.5f;
                color_val = (color_val > 1.0f) ? 1.0f : ((color_val < 0.0f) ? 0.0f : color_val);
                
                // Deep water base color + wave height gradient + diffuse shadow scaling
                float base_r = 5.0f;
                float base_g = 20.0f + (color_val * 70.0f) * (0.3f + 0.7f * diffuse);
                float base_b = 60.0f + (color_val * 160.0f) * (0.3f + 0.7f * diffuse);
                
                // Add the sharp white specular glint only where the light perfectly reflects
                int r = (int)(base_r + spec * 255.0f);
                int g = (int)(base_g + spec * 255.0f);
                int b = (int)(base_b + spec * 255.0f);
                
                pixels[i].r = (r > 255) ? 255 : (r < 0 ? 0 : r);
                pixels[i].g = (g > 255) ? 255 : (g < 0 ? 0 : g);
                pixels[i].b = (b > 255) ? 255 : (b < 0 ? 0 : b);
                pixels[i].a = 255; 
            }
        }

        // --- Graphic Render Chain ---
        UpdateTexture(texture, pixels);

        BeginDrawing();
            ClearBackground(BLACK);
            DrawTextureEx(texture, (Vector2){ 0, 0 }, 0.0f, (float)scale, WHITE);
            
            DrawFPS(10, 10);
            DrawText(TextFormat("Forcing Freq (Rad/s): %.2f", solver->omega), 10, 35, 16, GREEN);
            DrawText(TextFormat("Forcing Amp: %.2f", solver->gamma_p), 10, 55, 16, GREEN);
            DrawText("Drag Mouse to disrupt fluid. Arrows to change Physics.", 10, screenHeight - 25, 16, RAYWHITE);
        EndDrawing();
    }

    // --- Memory Deallocation Clean-Up Pipeline ---
    UnloadTexture(texture);
    free(screenImage.data);
    free(solver->h_next);
    free(solver->h_curr);
    free(solver->h_prev);
    free(solver);
    
    CloseWindow();
    return 0;
}
